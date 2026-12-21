import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.config import settings
from app.rate_limiting import rate_limit_storage
from app.repository import VideoRepository
from app.routers import videos as routes


@pytest.fixture(autouse=True)
def isolate_limiter():
    rate_limit_storage.clear()
    yield
    rate_limit_storage.clear()


@pytest.mark.parametrize(("method", "args"), [
    ("get_video_by_id", ("123",)),
    ("get_video_by_slug", ("missing",)),
    ("get_popular_videos", ()),
    ("get_suggestions", ()),
])
def test_repository_propagates_database_failures(monkeypatch, method, args):
    repo = VideoRepository()
    monkeypatch.setattr(repo, "_get_db", AsyncMock(side_effect=RuntimeError("database unavailable")))
    with pytest.raises(RuntimeError, match="database unavailable"):
        asyncio.run(getattr(repo, method)(*args))


@pytest.mark.parametrize(("path", "body", "empty_status"), [
    ("/api/get_popular_videos", {}, 200),
    ("/api/suggestions", {}, 200),
    ("/api/get_video_details", {"tweet_id": "123"}, 404),
    ("/api/get_video_by_slug", {"slug": "missing"}, 404),
])
def test_catalog_endpoints_distinguish_failure_from_empty(monkeypatch, path, body, empty_status):
    repo = VideoRepository()
    monkeypatch.setattr(routes, "get_video_repository", AsyncMock(return_value=repo))
    monkeypatch.setattr(routes, "get_database", AsyncMock(return_value={
        "video_trending": SimpleNamespace(find=lambda *_args, **_kwargs: SimpleNamespace(
            sort=lambda *_args, **_kwargs: SimpleNamespace(to_list=AsyncMock(return_value=[])),
        )),
    }))
    app = FastAPI()
    app.include_router(routes.router)
    client = TestClient(app, raise_server_exceptions=False)

    def request():
        return client.get(path) if body is None else client.post(path, json=body)

    monkeypatch.setattr(repo, "_get_db", AsyncMock(side_effect=RuntimeError("database unavailable")))
    assert request().status_code == 500

    class EmptyCursor:
        async def __aiter__(self):
            if False:
                yield None

        async def close(self):
            pass

        async def to_list(self, length=None):
            return []

    empty_collection = SimpleNamespace(
        find_one=AsyncMock(return_value=None),
        distinct=AsyncMock(return_value=[]),
        aggregate=lambda _pipeline, **_kwargs: EmptyCursor(),
    )
    monkeypatch.setattr(repo, "_get_db", AsyncMock(return_value={
        settings.mongo_tweet_collection: empty_collection,
        settings.mongo_annotation_collection: empty_collection,
    }))
    response = request()
    assert response.status_code == empty_status
    if path == "/api/get_popular_videos":
        assert response.json()["videos"] == []
    elif path == "/api/suggestions":
        assert all(not values for values in response.json().values())
