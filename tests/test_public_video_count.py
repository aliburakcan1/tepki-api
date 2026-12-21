import asyncio
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pymongo import MongoClient
from pymongo.errors import AutoReconnect

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("APP_ENV", "dev")

from app.config import settings
from app.rate_limiting import rate_limit_storage
from app.repository import VideoRepository
from app.routers import videos as routes


@pytest.mark.parametrize("expected", [42, 0])
def test_count_uses_active_tweets_and_caches_concurrent_requests(monkeypatch, expected):
    async def run():
        repo = VideoRepository()
        cursor = SimpleNamespace(to_list=AsyncMock(return_value=[{"count": expected}] if expected else []))
        collection = SimpleNamespace(aggregate=Mock(return_value=cursor))
        monkeypatch.setattr(repo, "_get_db", AsyncMock(return_value={
            settings.mongo_annotation_collection: collection,
        }))
        assert await asyncio.gather(*(repo.get_public_video_count() for _ in range(5))) == [expected] * 5
        pipeline = collection.aggregate.call_args.args[0]
        assert pipeline[0]["$match"] == {"is_deleted": {"$ne": True}, "tweet_id": {"$exists": True, "$ne": None}}
        assert pipeline[1]["$lookup"]["from"] == settings.mongo_tweet_collection
        assert pipeline[1]["$lookup"]["localField"] == "tweet_id"
        assert pipeline[1]["$lookup"]["foreignField"] == "id"
        assert pipeline[2]["$match"] == {"tweet": {"$elemMatch": {"is_deleted": {"$ne": True}}}}
        collection.aggregate.assert_called_once()
        cursor.to_list.assert_awaited_once_with(length=1)
        repo._video_count_expires = 0
        assert await repo.get_public_video_count() == expected
        assert collection.aggregate.call_count == 2

    asyncio.run(run())


@pytest.mark.skipif(not os.environ.get("COUNTER_TEST_MONGO_URI"), reason="Set COUNTER_TEST_MONGO_URI to a MongoDB 6.0+ URI")
def test_count_pipeline_excludes_deleted_and_missing_tweets():
    async def get_pipeline():
        repo = VideoRepository()
        cursor = SimpleNamespace(to_list=AsyncMock(return_value=[]))
        collection = SimpleNamespace(aggregate=Mock(return_value=cursor))
        repo._get_db = AsyncMock(return_value={settings.mongo_annotation_collection: collection})
        await repo.get_public_video_count()
        return collection.aggregate.call_args.args[0]

    pipeline = asyncio.run(get_pipeline())
    annotations = [
        {"tweet_id": "active"},
        {"tweet_id": "active"},
        {"tweet_id": "deleted"},
        {"tweet_id": "missing"},
        {"tweet_id": "no-flag"},
        {"tweet_id": "multiple"},
        {"tweet_id": "active", "is_deleted": True},
        {"tweet_id": None},
        {},
    ]
    tweets = [
        {"id": "active", "is_deleted": False},
        {"id": "deleted", "is_deleted": True},
        {"id": "no-flag"},
        {"id": "multiple", "is_deleted": True},
        {"id": "multiple", "is_deleted": False},
    ]
    lookup = pipeline[1]["$lookup"]
    assert lookup["localField"] == "tweet_id" and lookup["foreignField"] == "id"
    pipeline[1] = {"$lookup": {
        "let": {"join_id": "$tweet_id"},
        "pipeline": [
            {"$documents": tweets},
            {"$match": {"$expr": {"$eq": ["$id", "$$join_id"]}}},
        ],
        "as": lookup["as"],
    }}
    with MongoClient(os.environ["COUNTER_TEST_MONGO_URI"], serverSelectionTimeoutMS=7000) as client:
        db = client.get_default_database()
        assert list(db.aggregate([{"$documents": annotations}] + pipeline, maxTimeMS=5000)) == [{"count": 4}]
        assert list(db.aggregate(
            [{"$documents": [{"tweet_id": "deleted"}, {"tweet_id": "missing"}]}] + pipeline,
            maxTimeMS=5000,
        )) == []


def test_public_stats_reports_database_failure(monkeypatch):
    rate_limit_storage.clear()
    repo = SimpleNamespace(get_public_video_count=AsyncMock(side_effect=AutoReconnect("offline")))
    monkeypatch.setattr(routes, "get_video_repository", AsyncMock(return_value=repo))
    app = FastAPI()
    app.include_router(routes.router)
    response = TestClient(app).get("/api/stats/public")
    assert response.status_code == 503
    assert response.json() == {"detail": "Video catalog unavailable"}
    rate_limit_storage.clear()


def test_public_stats_returns_annotation_count(monkeypatch):
    rate_limit_storage.clear()
    repo = SimpleNamespace(get_public_video_count=AsyncMock(return_value=123))
    monkeypatch.setattr(routes, "get_video_repository", AsyncMock(return_value=repo))
    app = FastAPI()
    app.include_router(routes.router)
    response = TestClient(app).get("/api/stats/public")
    assert response.status_code == 200
    assert response.json() == {"video_count": 123}
    rate_limit_storage.clear()


def test_failed_count_is_not_cached(monkeypatch):
    async def run():
        repo = VideoRepository()
        cursor = SimpleNamespace(to_list=AsyncMock(side_effect=[AutoReconnect("offline"), [{"count": 3}]]))
        collection = SimpleNamespace(aggregate=Mock(return_value=cursor))
        monkeypatch.setattr(repo, "_get_db", AsyncMock(return_value={settings.mongo_annotation_collection: collection}))
        with pytest.raises(AutoReconnect):
            await repo.get_public_video_count()
        assert await repo.get_public_video_count() == 3
        assert collection.aggregate.call_count == 2

    asyncio.run(run())
