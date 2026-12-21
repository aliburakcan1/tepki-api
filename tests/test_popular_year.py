import asyncio
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("APP_ENV", "dev")

from app.config import settings
from app.rate_limiting import rate_limit_storage
from app.repository import VideoRepository
from app.routers import videos as routes


@pytest.fixture(autouse=True)
def isolate_limiter():
    rate_limit_storage.clear()
    yield
    rate_limit_storage.clear()


@pytest.mark.parametrize("now", [
    datetime(2024, 2, 29, 12, 0, tzinfo=timezone.utc),
    datetime(2025, 1, 1, 0, 0, tzinfo=timezone.utc),
])
def test_popular_calendar_year_uses_exact_utc_start(monkeypatch, now):
    class FrozenDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return now

    popular = AsyncMock(return_value=[])
    monkeypatch.setattr(routes, "datetime", FrozenDatetime)
    monkeypatch.setattr(routes, "get_video_repository", AsyncMock(return_value=SimpleNamespace(get_popular_videos=popular)))
    app = FastAPI()
    app.include_router(routes.router)
    response = TestClient(app).post("/api/get_popular_videos", json={"period": "year", "limit": 12})
    assert response.status_code == 200
    expected = int(datetime(now.year, 1, 1, tzinfo=timezone.utc).timestamp())
    popular.assert_awaited_once_with(days=7, limit=12, since=expected)


def test_popular_explicit_cutoff_filters_timestamp(monkeypatch):
    async def run():
        repo = VideoRepository()
        captured = []

        def aggregate(pipeline):
            captured.extend(pipeline)
            return SimpleNamespace(to_list=AsyncMock(return_value=[]))

        monkeypatch.setattr(repo, "_get_db", AsyncMock(return_value={
            settings.mongo_tweet_collection: SimpleNamespace(aggregate=aggregate),
        }))
        await repo.get_popular_videos(since=1704067200)
        assert captured[0]["$match"]["timestamp"] == {"$gte": 1704067200}
        assert captured[1] == {"$sort": {"views": -1}}

    asyncio.run(run())


def test_popular_rejects_unknown_period(monkeypatch):
    popular = AsyncMock(return_value=[])
    monkeypatch.setattr(routes, "get_video_repository", AsyncMock(return_value=SimpleNamespace(get_popular_videos=popular)))
    app = FastAPI()
    app.include_router(routes.router)
    response = TestClient(app).post("/api/get_popular_videos", json={"period": "unknown"})
    assert response.status_code == 422
    popular.assert_not_awaited()
