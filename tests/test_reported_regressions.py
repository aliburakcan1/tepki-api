import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from starlette.requests import Request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import firebase_auth, main
from app.config import Settings, settings
from app.qdrant_store import SearchUnavailable, qdrant_store
from app.rate_limiting import check_rate_limit, rate_limit_storage
from app.repository import VideoRepository
from app.routers import videos as routes
from app.search import search_service


@pytest.fixture(autouse=True)
def isolate_limiter():
    rate_limit_storage.clear()
    yield
    rate_limit_storage.clear()


def configured_settings(**overrides):
    return Settings(
        _env_file=None,
        **{
            "app_env": "dev",
            "atlas_username": "test",
            "atlas_password": "test",
            "atlas_cluster_address": "example.invalid",
            "atlas_database": None,
            **overrides,
        },
    )


@pytest.mark.parametrize("page,count,has_more", [(1, 12, True), (2, 12, True), (3, 1, False), (4, 0, False)])
def test_latest_videos_has_more_uses_extra_record(monkeypatch, page, count, has_more):
    catalog = [
        {"tweet_id": str(i), "title": f"Video {i}", "url": f"https://x.com/i/status/{i}", "content": "private"}
        for i in range(25)
    ]
    latest = AsyncMock(side_effect=lambda skip, limit: catalog[skip:skip + limit])
    monkeypatch.setattr(routes, "get_video_repository", AsyncMock(return_value=SimpleNamespace(get_latest_videos=latest)))
    client = TestClient(main.app)
    response = client.post("/api/new_videos", json={"page": page, "limit": 12})
    assert response.status_code == 200
    data = response.json()
    assert data["has_more"] is has_more
    assert len(data["videos"]) == count
    assert all("content" not in video for video in data["videos"])
    latest.assert_awaited_once_with(skip=(page - 1) * 12, limit=13)


def test_latest_videos_database_failure_is_not_empty_success(monkeypatch):
    from pymongo.errors import AutoReconnect

    repo = VideoRepository()
    monkeypatch.setattr(repo, "_get_db", AsyncMock(side_effect=AutoReconnect("offline")))
    monkeypatch.setattr(routes, "get_video_repository", AsyncMock(return_value=repo))
    response = TestClient(main.app).post("/api/new_videos", json={"page": 1, "limit": 12})
    assert response.status_code == 503


def test_latest_videos_stable_order_and_legacy_clamping(monkeypatch):
    async def run():
        repo = VideoRepository()
        aggregate = SimpleNamespace(aggregate=lambda pipeline: capture_pipeline(pipeline))
        captured = []

        def capture_pipeline(pipeline):
            captured.extend(pipeline)
            return SimpleNamespace(to_list=AsyncMock(return_value=[]))

        monkeypatch.setattr(repo, "_get_db", AsyncMock(return_value={settings.mongo_tweet_collection: aggregate}))
        await repo.get_latest_videos(skip=12, limit=13)
        assert {"$sort": {"inserted_at": -1, "_id": -1}} in captured
        assert {"$skip": 12} in captured
        assert {"$limit": 13} in captured

    asyncio.run(run())
    latest = AsyncMock(return_value=[])
    monkeypatch.setattr(routes, "get_video_repository", AsyncMock(return_value=SimpleNamespace(get_latest_videos=latest)))
    response = TestClient(main.app).post("/api/new_videos", json={"page": 0, "limit": 1001})
    assert response.status_code == 200 and response.json()["has_more"] is False
    latest.assert_awaited_once_with(skip=0, limit=1001)


def test_unranked_search_refill_stops_at_candidate_budget(monkeypatch):
    async def run():
        repo = VideoRepository()
        depths = []

        async def candidates(query, depth, exclude):
            depths.append(depth)
            assert depth <= 10000, "Search refill exceeded the candidate budget"
            return [{"tweet_id": str(i)} for i in range(depth)]

        fallback = AsyncMock(return_value={"videos": [], "fallback_used": True, "search_backend": "mongodb"})
        monkeypatch.setattr(search_service, "candidates", candidates)
        monkeypatch.setattr(repo, "_hydrate_hits", AsyncMock(return_value=[]))
        monkeypatch.setattr(repo, "_keyword_search", fallback)
        result = await repo._search("many stale hits", page=1, limit=12, exclude_tweet_id="source")
        assert depths[-1] == 10000
        assert max(depths) <= 10000
        assert len(depths) <= 11
        assert result["fallback_used"] and result["search_backend"] == "mongodb"
        fallback.assert_awaited_once_with(
            "many stale hits", 1, 12, "source", queries=["many stale hits"], sort=None, filters=None
        )

    asyncio.run(run())


def test_unranked_deep_page_over_budget_does_not_query_qdrant(monkeypatch):
    async def run():
        repo = VideoRepository()
        candidates = AsyncMock(side_effect=AssertionError("Oversized Qdrant request"))
        fallback = AsyncMock(return_value={"fallback_used": True})
        monkeypatch.setattr(search_service, "candidates", candidates)
        monkeypatch.setattr(repo, "_keyword_search", fallback)
        assert (await repo._search("q", page=1001, limit=12, exclude_tweet_id="source"))["fallback_used"]
        candidates.assert_not_awaited()

    asyncio.run(run())


def test_unranked_budget_preserves_filled_page_and_fallback_failure(monkeypatch):
    async def run():
        from pymongo.errors import AutoReconnect

        repo = VideoRepository()
        monkeypatch.setattr(settings, "search_max_candidates", 13)
        hits = [{"tweet_id": str(i)} for i in range(13)]
        monkeypatch.setattr(search_service, "candidates", AsyncMock(return_value=hits))
        monkeypatch.setattr(repo, "_hydrate_hits", AsyncMock(return_value=hits))
        fallback = AsyncMock(side_effect=AutoReconnect("Mongo offline"))
        monkeypatch.setattr(repo, "_keyword_search", fallback)
        result = await repo._search("q", page=1, limit=12, exclude_tweet_id="source")
        assert len(result["videos"]) == 12 and result["has_more"]
        fallback.assert_not_awaited()
        monkeypatch.setattr(repo, "_hydrate_hits", AsyncMock(return_value=[]))
        with pytest.raises(AutoReconnect):
            await repo._search("q", page=1, limit=12, exclude_tweet_id="source")

    asyncio.run(run())


def test_revocation_enabled_by_default_and_required_in_prod(monkeypatch):
    monkeypatch.delenv("FIREBASE_CHECK_REVOKED", raising=False)
    assert configured_settings().firebase_check_revoked is True
    assert configured_settings(app_env="prod", qdrant_sync_enabled=False).firebase_check_revoked is True
    assert configured_settings(firebase_check_revoked=False).firebase_check_revoked is False
    with pytest.raises(ValueError, match="FIREBASE_CHECK_REVOKED"):
        configured_settings(app_env="prod", qdrant_sync_enabled=False, firebase_check_revoked=False)


@pytest.mark.parametrize("error_name,status", [("RevokedIdTokenError", 401), ("UserDisabledError", 403)])
def test_revoked_and_disabled_tokens_are_rejected(monkeypatch, error_name, status):
    from firebase_admin import auth

    monkeypatch.setattr(firebase_auth, "get_firebase_app", lambda: object())
    monkeypatch.setattr(settings, "firebase_check_revoked", True)
    seen = []

    def verify(token, app, check_revoked):
        seen.append(check_revoked)
        if check_revoked:
            raise getattr(auth, error_name)("no longer authorized")
        return {"uid": "revoked-user", "admin": True}

    monkeypatch.setattr(auth, "verify_id_token", verify)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(firebase_auth.verify_firebase_token("test-token"))
    assert exc.value.status_code == status
    assert seen == [True]


def test_revocation_without_credentials_fails_closed(monkeypatch):
    import google.auth
    from google.auth.exceptions import DefaultCredentialsError

    monkeypatch.setattr(firebase_auth, "_app", None)
    monkeypatch.setattr(settings, "firebase_check_revoked", True)
    monkeypatch.setattr(settings, "firebase_project_id", "test-project")

    def missing_credentials():
        raise DefaultCredentialsError("No test credentials")

    monkeypatch.setattr(google.auth, "default", missing_credentials)
    with pytest.raises(HTTPException) as exc:
        firebase_auth.get_firebase_app()
    assert exc.value.status_code == 503
    assert firebase_auth._app is None


def test_firebase_revocation_provider_error_is_503(monkeypatch):
    from firebase_admin import auth
    from firebase_admin.exceptions import UnavailableError

    monkeypatch.setattr(firebase_auth, "get_firebase_app", lambda: object())

    def offline(*args):
        raise UnavailableError("Firebase unavailable")

    monkeypatch.setattr(auth, "verify_id_token", offline)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(firebase_auth.verify_firebase_token("test-token"))
    assert exc.value.status_code == 503


def test_health_mongodb_outage_returns_503(monkeypatch):
    monkeypatch.setattr(main, "get_stats", AsyncMock(return_value={"error": "Mongo unavailable"}))
    response = TestClient(main.app).get("/health")
    assert response.status_code == 503
    assert response.json()["status"] == "unhealthy"


@pytest.mark.parametrize("failure", [SearchUnavailable("offline"), TimeoutError(), None])
def test_health_configured_qdrant_outage_returns_503(monkeypatch, failure):
    monkeypatch.setattr(main, "get_stats", AsyncMock(return_value={"is_loaded": True, "active_videos": 25}))
    monkeypatch.setattr(settings, "qdrant_cluster_endpoint", "https://example.invalid")
    monkeypatch.setattr(settings, "qdrant_api_key", "test")
    monkeypatch.setattr(qdrant_store, "refresh_ready", AsyncMock(side_effect=failure, return_value=False))
    monkeypatch.setattr(main, "get_tweet_deletion_checker", AsyncMock(return_value=SimpleNamespace(get_stats=lambda: {})))
    response = TestClient(main.app).get("/health")
    assert response.status_code == 503
    assert response.json()["status"] == "unhealthy"


@pytest.mark.parametrize("configured", [True, False])
def test_health_healthy_or_intentionally_keyword_only_returns_200(monkeypatch, configured):
    monkeypatch.setattr(main, "get_stats", AsyncMock(return_value={"is_loaded": True, "active_videos": 25}))
    monkeypatch.setattr(settings, "qdrant_cluster_endpoint", "https://example.invalid" if configured else None)
    monkeypatch.setattr(settings, "qdrant_api_key", "test" if configured else None)
    ready = AsyncMock(return_value=True)
    monkeypatch.setattr(qdrant_store, "refresh_ready", ready)
    monkeypatch.setattr(main, "get_tweet_deletion_checker", AsyncMock(return_value=SimpleNamespace(get_stats=lambda: {})))
    response = TestClient(main.app).get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert ready.await_count == int(configured)


def test_rotating_session_ids_cannot_reset_rate_limit(monkeypatch):
    async def run():
        rate_limit_storage.clear()
        monkeypatch.setattr(settings, "rate_limit_calls", 2)
        monkeypatch.setattr(settings, "rate_limit_period", 60)

        def request(session, peer="203.0.113.7"):
            return Request({
                "type": "http", "method": "POST", "path": "/api/videos",
                "client": (peer, 1234), "headers": [(b"x-session-id", session.encode())],
            })

        try:
            await check_rate_limit(request("made-up-1"))
            await check_rate_limit(request("made-up-2"))
            with pytest.raises(HTTPException) as exc:
                await check_rate_limit(request("made-up-3"))
            assert exc.value.status_code == 429
            await check_rate_limit(request("made-up-1", peer="203.0.113.8"))
        finally:
            rate_limit_storage.clear()

    asyncio.run(run())
