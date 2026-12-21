import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.annotations.public_metadata import parse_metadata
from app.annotations.service import AnnotationContributionService
from app.repository import VideoRepository
from app.routers import videos as routes


@pytest.mark.parametrize("provider,username,expected", [
    ("fxtwitter", "Valid_User", "Valid_User"),
    ("syndication", "Valid_User", "Valid_User"),
    ("fxtwitter", "invalid/name", None),
    ("syndication", "valid\n", None),
    ("fxtwitter", None, None),
])
def test_provider_author(provider, username, expected):
    video_url = "https://video.twimg.com/video.mp4"
    if provider == "fxtwitter":
        payload = {"tweet": {"id": "123", "created_timestamp": 1700000000,
                             "author": {"screen_name": username},
                             "media": {"videos": [{"duration": 1, "url": video_url}]}}}
    else:
        payload = {"id_str": "123", "created_at": "2023-11-14T22:13:20Z",
                   "user": {"screen_name": username},
                   "mediaDetails": [{"type": "video", "video_info": {
                       "duration_millis": 1000, "variants": [{"content_type": "video/mp4", "url": video_url}]}}]}
    assert parse_metadata("123", payload, provider)["author_username"] == expected


@pytest.mark.parametrize("existing,provider,expected", [
    (None, "source_user", "source_user"),
    ("old_user", None, "old_user"),
    ("old_user", "bad/name", "old_user"),
    ("old_user", "new_user", "new_user"),
])
def test_transaction_persists_author_without_erasing_known_value(existing, provider, expected):
    service = AnnotationContributionService.__new__(AnnotationContributionService)
    doc = {"author_uid": "admin", "status": "draft", "revision": 1, "tweet_id": "123",
           "fields": {"title": "Title"}, "base_fields": None}
    tweet = {"_id": "tweet", "id": "123", "embed_only": True}
    if existing is not None:
        tweet["author_username"] = existing
    metadata = {"timestamp": 1700000000, "download_link": "url", "media_duration": 1,
                "views": None, "sensitive": False, "author_username": provider}
    service.contributions = SimpleNamespace(find_one=AsyncMock(return_value=doc),
                                             find_one_and_update=AsyncMock(return_value=doc))
    service.publications = SimpleNamespace(find_one_and_update=AsyncMock())
    service.annotations = SimpleNamespace(insert_one=AsyncMock())
    service.tweets = SimpleNamespace(find_one=AsyncMock(return_value=tweet), update_one=AsyncMock())
    service._published_document = AsyncMock(return_value=None)
    service._tweet_known = AsyncMock(return_value=True)
    asyncio.run(service._approve_in_transaction(None, "admin", "id", 1, None, None,
                                               direct=True, resolved_metadata=metadata))
    updates = service.tweets.update_one.await_args.args[1]["$set"]
    assert updates.get("author_username", existing) == expected


def test_transaction_stores_author_for_new_tweet():
    service = AnnotationContributionService.__new__(AnnotationContributionService)
    doc = {"author_uid": "admin", "status": "draft", "revision": 1, "tweet_id": "123",
           "fields": {"title": "Title"}, "base_fields": None}
    service.contributions = SimpleNamespace(find_one=AsyncMock(return_value=doc),
                                             find_one_and_update=AsyncMock(return_value=doc))
    service.publications = SimpleNamespace(find_one_and_update=AsyncMock())
    service.annotations = SimpleNamespace(insert_one=AsyncMock())
    service.tweets = SimpleNamespace(insert_one=AsyncMock())
    service._published_document = AsyncMock(return_value=None)
    service._tweet_known = AsyncMock(return_value=False)
    metadata = {"timestamp": 1700000000, "download_link": "url", "media_duration": 1,
                "views": None, "sensitive": False, "author_username": "source_user"}
    asyncio.run(service._approve_in_transaction(None, "admin", "id", 1, None, None,
                                               direct=True, resolved_metadata=metadata))
    assert service.tweets.insert_one.await_args.args[0]["author_username"] == "source_user"


@pytest.mark.parametrize("username,expected", [
    ("Source_User", "Source_User"), (None, None), ("bad/name", None), ("valid\n", None),
])
def test_video_response_validates_author(username, expected):
    video = asyncio.run(VideoRepository()._build_video_dict({"id": "123", "author_username": username}, None))
    assert video["author_username"] == expected
    assert video["url"] == f"https://x.com/{expected or 'i'}/status/123"


@pytest.mark.parametrize("endpoint,query,method", [
    ("/api/videos", {"query": "test", "page": 1, "limit": 1}, "search_videos"),
    ("/api/similar_videos", {"tweet_id": "123", "limit": 1}, "find_similar_videos"),
])
def test_search_response_retains_author(monkeypatch, endpoint, query, method):
    result = {"videos": [{"tweet_id": "123", "title": "test", "url": "https://x.com/source/status/123",
                          "author_username": "source"}], "total": 1, "has_more": False,
              "total_is_exact": True, "search_backend": "mongodb", "fallback_used": False}
    monkeypatch.setattr(routes, "get_video_repository",
                        AsyncMock(return_value=SimpleNamespace(**{method: AsyncMock(return_value=result)})))
    app = FastAPI()
    app.include_router(routes.router)
    response = TestClient(app).post(endpoint, json=query)
    assert response.status_code == 200
    assert response.json()["videos"][0]["author_username"] == "source"
