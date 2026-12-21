import asyncio
import re
import random
import os
from datetime import datetime, timezone
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from pydantic import ValidationError
from pymongo.errors import AutoReconnect
from pymongo.errors import DuplicateKeyError
from qdrant_client import models
from qdrant_client.http.models import QueryResponse
from qdrant_client.http.exceptions import UnexpectedResponse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import Settings, settings
from app.models import VideoQuery, SimilarVideosQuery
from app.qdrant_store import QdrantStore, SearchUnavailable, qdrant_store
from app.qdrant_sync import QdrantSync
from app.repository import VideoRepository
from app.routers import videos as routes
from app.search import SearchService, search_service
from app.search_text import content_hash, point_id, prepare_search_text


@pytest.mark.skipif(os.environ.get("RANDOM_MONGO_INTEGRATION") != "1",
                    reason="Explicit read-only dev MongoDB integration check")
def test_random_date_precedence_on_real_mongo():
    from bson import ObjectId
    from datetime import timedelta
    from motor.motor_asyncio import AsyncIOMotorClient

    async def run():
        assert settings.app_env == "dev" and settings.atlas_database == "reaction-dev"
        now = datetime.now(timezone.utc)
        old, recent = now - timedelta(days=90), now - timedelta(days=1)
        old_id, recent_id = ObjectId.from_datetime(old), ObjectId.from_datetime(recent)
        docs = [
            {"_id": old_id, "case": "approved_edit", "updated_at": recent},
            {"_id": recent_id, "case": "old_update", "updated_at": old},
            {"_id": old_id, "case": "created", "created_at": recent},
            {"_id": recent_id, "case": "old_created", "created_at": old},
            {"_id": old_id, "case": "legacy_old"},
            {"_id": recent_id, "case": "legacy_new"},
            {"_id": old_id, "case": "invalid_date", "updated_at": "bad", "created_at": recent},
            {"_id": old_id, "case": "future", "updated_at": now + timedelta(days=1)},
            {"_id": old_id, "case": "array", "updated_at": [recent]},
            {"_id": recent_id, "case": "array_fallback", "updated_at": [old]},
            {"_id": old_id, "case": "boundary", "updated_at": now - timedelta(days=30)},
        ]
        client = AsyncIOMotorClient(settings.mongodb_url)
        try:
            result = await client[settings.atlas_database].command({
                "aggregate": 1, "cursor": {},
                "pipeline": [{"$documents": docs}, {"$match": VideoRepository._random_recent_match(now, 30)}],
                "maxTimeMS": 5000,
            })
            assert {doc["case"] for doc in result["cursor"]["firstBatch"]} == {
                "approved_edit", "created", "legacy_new", "invalid_date", "boundary", "array_fallback",
            }
        finally:
            client.close()
    asyncio.run(run())


def test_random_weighting_empty_recent_and_failures(monkeypatch):
    async def run():
        repo = VideoRepository()
        recent = {"tweet_id": "1", "title": "Recent", "tweet": {"id": "1"}}
        archive = {"tweet_id": "2", "title": "Archive", "tweet": {"id": "2"}}
        calls = []

        async def sample(excluded, match):
            calls.append((excluded, match))
            return recent if match is not None else archive

        monkeypatch.setattr(repo, "_sample_random_annotation", sample)
        monkeypatch.setattr(settings, "random_recent_probability", 0.7)
        generator = random.Random(42)
        monkeypatch.setattr(random, "random", generator.random)
        result_ids = [(await repo.get_random_video(["9"]))["tweet_id"] for _ in range(4000)]
        assert 0.68 < result_ids.count("1") / len(result_ids) < 0.72
        assert all(excluded == ["9"] for excluded, _ in calls)
        monkeypatch.setattr(random, "random", lambda: 0.0)
        monkeypatch.setattr(repo, "_sample_random_annotation", AsyncMock(side_effect=[None, archive]))
        assert (await repo.get_random_video())["tweet_id"] == "2"
        monkeypatch.setattr(repo, "_sample_random_annotation", AsyncMock(side_effect=AutoReconnect("offline")))
        with pytest.raises(AutoReconnect):
            await repo.get_random_video()
    asyncio.run(run())


def test_random_rejected_sample_checks_exact_pool_and_releases_oldest(monkeypatch):
    class Collection:
        def __init__(self, responses):
            self.responses = responses
            self.pipelines = []

        def aggregate(self, pipeline, **options):
            assert options["maxTimeMS"] == 5000
            self.pipelines.append(pipeline)
            return SimpleNamespace(to_list=AsyncMock(return_value=self.responses.pop(0)))

    async def run():
        doc = {"tweet_id": "1", "title": "Active", "tweet": {"id": "1"}}
        collection = Collection([[], [doc]])
        repo = VideoRepository()
        repo._db = {settings.mongo_annotation_collection: collection}
        result = await repo._sample_random_annotation(["2"], None)
        assert result == doc
        assert collection.pipelines[0][0] == {"$sample": {"size": 64}}
        assert collection.pipelines[1][0]["$match"]["tweet_id"]["$nin"] == ["2"]
        assert collection.pipelines[1][-1] == {"$sample": {"size": 1}}
        assert collection.pipelines[1][1]["$lookup"]["pipeline"][0] == {"$match": {"is_deleted": {"$ne": True}}}
        assert collection.pipelines[1][0]["$match"]["is_deleted"] == {"$ne": True}

        collection.responses = [[], [doc]]
        recent = repo._random_recent_match(datetime.now(timezone.utc), 30)
        assert await repo._sample_random_annotation([], recent) == doc
        assert collection.pipelines[-2][0] == {"$sample": {"size": 64}}
        assert collection.pipelines[-1][0]["$match"]["$or"] == recent["$or"]
        assert collection.pipelines[-1][1] == {"$sample": {"size": 64}}

        collection.responses = [[doc]]
        monkeypatch.setattr(repo, "_sample_random_annotation", AsyncMock(return_value=None))
        monkeypatch.setattr(random, "random", lambda: 1.0)
        assert (await repo.get_random_video(["1", "2"]))["tweet_id"] == "1"
        pipeline = collection.pipelines[-1]
        assert pipeline[-3]["$set"]["seen_order"]["$indexOfArray"] == [["1", "2"], "$tweet_id"]
        assert pipeline[-2]["$sort"]["seen_order"] == 1
        collection.responses = [[]]
        assert await repo.get_random_video(["1"]) is None
    asyncio.run(run())


def test_random_http_exclusion_validation_and_error_status(monkeypatch):
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[routes.check_rate_limit] = lambda: "ok"
    repo = SimpleNamespace(get_random_video=AsyncMock(return_value={"tweet_id": "1", "content": "omit"}))
    monkeypatch.setattr(routes, "get_video_repository", AsyncMock(return_value=repo))
    with TestClient(app) as http:
        response = http.get("/api/get_random_reaction", params=[("exclude_ids", "9"), ("exclude_ids", "8")])
        assert response.json() == {"tweet_id": "1"}
        repo.get_random_video.assert_awaited_once_with(exclude_ids=["9", "8"])
        assert http.get("/api/get_random_reaction", params={"exclude_ids": "bad"}).status_code == 422
        assert http.get("/api/get_random_reaction", params=[("exclude_ids", "1")] * 51).status_code == 422
        repo.get_random_video.side_effect = AutoReconnect("offline")
        assert http.get("/api/get_random_reaction").status_code == 500
        repo.get_random_video.side_effect = None
        repo.get_random_video.return_value = None
        assert http.get("/api/get_random_reaction").status_code == 404


def test_text_and_identity():
    text = prepare_search_text({
        "title": "  Arda  Turan ", "content": "-", "people": ["Arda Turan", None],
        "tags": ["futbol", "-", ""], "sport": ["spor"], "description": "sevin\u00e7",
    })
    assert text == "Arda Turan sevin\u00e7 futbol spor"
    assert point_id("18446744073709551615") == point_id("18446744073709551615")
    assert point_id("12") != point_id("13")
    assert content_hash(text, 1) != content_hash(text + "!", 1)
    assert content_hash(text, 1) != content_hash(text, 2)


def _settings(**overrides):
    base = dict(
        _env_file=None, atlas_username="test", atlas_password="test",
        atlas_cluster_address="example.invalid",
    )
    return Settings(**(base | overrides))


def test_environment_mapping_and_input_contract(monkeypatch):
    for key in ("APP_ENV", "ATLAS_DATABASE", "QDRANT_SYNC_ENABLED", "QDRANT_COLLECTION",
                "TWEET_DELETION_CHECKER_ENABLED", "QDRANT_WRITER_ENV"):
        monkeypatch.delenv(key, raising=False)
    prod = _settings(app_env="prod")
    assert prod.atlas_database == "reaction"
    assert (prod.mongo_tweet_collection, prod.mongo_annotation_collection) == ("tweet", "annotation")
    assert prod.qdrant_collection == "tepki-videos-prod"
    assert prod.qdrant_versioned_collection == "tepki-videos-prod-v1"
    assert prod.qdrant_sync_enabled and prod.tweet_deletion_checker_enabled
    assert (prod.new_relic_app_name, prod.new_relic_environment) == ("Tepki SVC (prod)", "prod")

    dev = _settings(app_env="dev", atlas_database="reaction-dev", new_relic_app_name="Tepki SVC (prod)")
    assert dev.atlas_database == "reaction-dev"
    assert (dev.mongo_tweet_collection, dev.mongo_annotation_collection) == ("tweet", "annotation")
    # Each environment owns and writes its own index.
    assert (dev.qdrant_collection, dev.qdrant_versioned_collection) == ("tepki-videos-dev", "tepki-videos-dev-v1")
    assert dev.qdrant_sync_enabled and not dev.tweet_deletion_checker_enabled
    assert (dev.new_relic_app_name, dev.new_relic_environment) == ("Tepki SVC (dev)", "dev")

    for invalid in (
        {"app_env": "dev", "atlas_database": "reaction"},
        {"app_env": "prod", "atlas_database": "reaction-dev"},
        {"app_env": "staging"},
        {},
        {"app_env": "dev", "qdrant_collection": "tepki-videos-prod"},
        {"app_env": "prod", "qdrant_collection": "tepki-videos-dev"},
    ):
        with pytest.raises(ValidationError):
            _settings(**invalid)
    assert _settings(app_env="dev", qdrant_collection="tepki-videos-v2-dev").qdrant_collection == "tepki-videos-v2-dev"
    assert not _settings(app_env="dev", qdrant_sync_enabled=False).qdrant_sync_enabled
    for data in (
        {"query": "q", "page": 0, "limit": 1},
        {"query": "q", "page": 1, "limit": 0},
        {"query": "q", "page": 1, "limit": 1, "use_reranking": True},
    ):
        with pytest.raises(ValidationError):
            VideoQuery(**data)
    with pytest.raises(ValidationError):
        SimilarVideosQuery(tweet_id="1", use_reranking=True)
    assert VideoQuery(query="q", page=7, limit=20, use_reranking=False)


def test_hybrid_query_shape(monkeypatch):
    async def run():
        client = SimpleNamespace(query_points=AsyncMock(return_value=QueryResponse(points=[
            models.ScoredPoint(id=1, score=0.1, version=1, payload={"tweet_id": "large-id"}),
        ])))
        monkeypatch.setattr(qdrant_store, "client", client)
        monkeypatch.setattr(qdrant_store, "ready", True)
        hits = await SearchService().candidates("futbol", 141, "excluded")
        query = client.query_points.call_args.kwargs
        assert all(prefetch.limit == 141 for prefetch in query["prefetch"])
        assert query["prefetch"][0].query.text == "query: futbol"
        assert query["prefetch"][1].query.options == {"language": "turkish"}
        assert query["query"].rrf.k == 60
        assert query["query_filter"].must_not[0].match.value == "excluded"
        assert query["with_payload"] == ["tweet_id"]
        assert hits[0]["tweet_id"] == "large-id"
    asyncio.run(run())


def test_pagination_beyond_100_and_stale_refill(monkeypatch):
    async def run():
        repo = VideoRepository()
        monkeypatch.setattr(repo, "_alias_queries", AsyncMock(side_effect=lambda query: [query]))
        depths = []
        async def candidates(query, depth, exclude):
            depths.append(depth)
            return [{"tweet_id": str(i)} for i in range(min(depth, 180))]
        async def hydrate(hits):
            return [hit for hit in hits if int(hit["tweet_id"]) >= 5]
        monkeypatch.setattr(search_service, "candidates", candidates)
        monkeypatch.setattr(repo, "_hydrate_hits", hydrate)
        result = await repo._search("q", page=7, limit=20)
        assert depths == [141, 282]
        assert result["videos"][0]["tweet_id"] == "125"
        assert len(result["videos"]) == 20
        assert result["has_more"]
        assert result["search_backend"] == "qdrant"
        assert not result["total_is_exact"]
    asyncio.run(run())


def test_empty_is_not_fallback_and_provider_failure_is(monkeypatch):
    async def run():
        repo = VideoRepository()
        monkeypatch.setattr(repo, "_alias_queries", AsyncMock(side_effect=lambda query: [query]))
        fallback = AsyncMock(return_value={"fallback_used": True, "search_backend": "mongodb"})
        monkeypatch.setattr(repo, "_keyword_search", fallback)
        monkeypatch.setattr(search_service, "candidates", AsyncMock(return_value=[]))
        empty = await repo.search_videos("q")
        assert empty["videos"] == [] and not empty["fallback_used"]
        fallback.assert_not_called()
        monkeypatch.setattr(search_service, "candidates", AsyncMock(side_effect=SearchUnavailable("offline")))
        assert (await repo.search_videos("q"))["fallback_used"]
        fallback.assert_awaited_once()
        monkeypatch.setattr(search_service, "candidates", AsyncMock(side_effect=ValueError("bug")))
        with pytest.raises(ValueError):
            await repo.search_videos("q")
    asyncio.run(run())


def test_similar_uses_shared_text_and_excludes_source(monkeypatch):
    async def run():
        repo = VideoRepository()
        monkeypatch.setattr(repo, "_hydrate_hits", AsyncMock(return_value=[{"title": "Arda Turan", "tags": ["futbol"]}]))
        search = AsyncMock(return_value={"videos": []})
        monkeypatch.setattr(repo, "_search", search)
        await repo.find_similar_videos("source", limit=6)
        assert search.call_args.args == ("Arda Turan futbol", 1, 6, "source", "0")
    asyncio.run(run())


def test_provider_and_fallback_failure_surfaces_as_503(monkeypatch):
    async def run():
        repo = SimpleNamespace(search_videos=AsyncMock(side_effect=AutoReconnect("mongo offline")))
        monkeypatch.setattr(routes, "get_video_repository", AsyncMock(return_value=repo))
        with pytest.raises(HTTPException) as exc:
            await routes.search_videos(VideoQuery(query="q", page=1, limit=1), "session", None)
        assert exc.value.status_code == 503
    asyncio.run(run())






def test_transport_retries_without_swallowing_bad_requests(monkeypatch):
    async def run():
        store = QdrantStore()
        monkeypatch.setattr(asyncio, "sleep", AsyncMock())
        unavailable = UnexpectedResponse(503, "unavailable", b"unavailable", {})
        operation = AsyncMock(side_effect=unavailable)
        with pytest.raises(SearchUnavailable):
            await store.call(operation)
        assert operation.await_count == 3
        bad_request = UnexpectedResponse(400, "bad request", b"invalid vector dimension", {})
        operation = AsyncMock(side_effect=bad_request)
        with pytest.raises(UnexpectedResponse):
            await store.call(operation)
        assert operation.await_count == 1
        inference_error = UnexpectedResponse(400, "inference", b"inference service unavailable", {})
        with pytest.raises(SearchUnavailable):
            await store.call(AsyncMock(side_effect=inference_error))
    asyncio.run(run())




def test_http_response_metadata_and_reranker_rejection(monkeypatch):
    from fastapi import FastAPI
    import httpx

    async def run():
        app = FastAPI()
        app.include_router(routes.router)
        app.dependency_overrides[routes.check_rate_limit] = lambda: None
        result = {
            "videos": [{"tweet_id": "18446744073709551615", "title": "video", "url": "https://example.invalid"}],
            "total": 142, "has_more": True, "total_is_exact": False,
            "search_backend": "qdrant", "fallback_used": False,
        }
        repo = SimpleNamespace(search_videos=AsyncMock(return_value=result))
        monkeypatch.setattr(routes, "get_video_repository", AsyncMock(return_value=repo))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post("/api/videos", json={"query": "q", "page": 7, "limit": 20})
            assert response.status_code == 200
            data = response.json()
            assert data["has_more"] and not data["fallback_used"]
            assert data["videos"][0]["tweet_id"] == "18446744073709551615"
            assert repo.search_videos.call_args.kwargs["sort"] == "relevance"
            response = await client.post("/api/videos", json={"query": "q", "page": 1, "limit": 20, "sort": "newest"})
            assert response.status_code == 200
            assert repo.search_videos.call_args.kwargs["sort"] == "newest"
            response = await client.post("/api/videos", json={"query": "q", "page": 1, "limit": 20, "sort": "invalid"})
            assert response.status_code == 422
            response = await client.post("/api/videos", json={
                "query": "q", "page": 1, "limit": 20, "use_reranking": True,
            })
            assert response.status_code == 422
            result.update(search_backend="mongodb", fallback_used=True, total_is_exact=True)
            response = await client.post("/api/videos", json={"query": "q", "page": 1, "limit": 20})
            assert response.json()["fallback_used"]
    asyncio.run(run())


def test_source_deduplicates_across_batch_boundaries(monkeypatch):
    async def run():
        class Collection:
            def aggregate(self, pipeline, **kwargs):
                assert kwargs["batchSize"] == 1
                async def cursor():
                    yield {"tweet_id": "1", "title": "first"}
                    yield {"tweet_id": "2", "title": "second"}
                    yield {"tweet_id": "1", "title": "duplicate"}
                return cursor()
        sync = QdrantSync()
        sync.db = {settings.mongo_annotation_collection: Collection()}
        monkeypatch.setattr(settings, "qdrant_batch_size", 1)
        batches = [batch async for batch in sync._active_batches()]
        assert batches == [
            {"1": {"tweet_id": "1", "title": "first"}},
            {"2": {"tweet_id": "2", "title": "second"}},
        ]
    asyncio.run(run())


def test_weighted_search_uses_exact_weights_and_does_not_overpower_hybrid():
    import math

    videos = [
        {"tweet_id": "a", "timestamp": 100, "inserted_at": 999, "views": 0},
        {"tweet_id": "b", "timestamp": 200, "views": 100},
        {"tweet_id": "c", "timestamp": 300, "views": 10000},
    ]
    hits = [{"tweet_id": tid, "score": score} for tid, score in [("a", 1), ("b", .95), ("c", .7)]]
    hits.append({"tweet_id": "b", "score": .1})
    ranked = VideoRepository._sort_search_videos(videos, hits, "relevance")
    assert [video["tweet_id"] for video in ranked] == ["b", "a", "c"]
    assert ranked[0]["score"] == pytest.approx(.9 * .95 + .05 * .5 + .05 * math.log1p(100) / math.log1p(10000))
    assert ranked[1]["score"] == pytest.approx(.9)
    assert ranked[2]["score"] == pytest.approx(.9 * .7 + .05 + .05)


def test_newest_uses_publication_then_added_date_and_stable_ties(caplog):
    videos = [
        {"tweet_id": "a", "timestamp": 100, "inserted_at": 999, "views": "10"},
        {"tweet_id": "b", "timestamp": 0, "inserted_at": 200, "views": 20},
        {"tweet_id": "c", "timestamp": "invalid", "inserted_at": 200, "views": 20},
        {"tweet_id": "d"},
    ]
    hits = [{"tweet_id": video["tweet_id"], "score": 1} for video in videos]
    assert [video["tweet_id"] for video in VideoRepository._sort_search_videos(videos, hits, "newest")] == ["b", "c", "a", "d"]
    assert "Invalid search metric field=timestamp" in caplog.text
    assert [video["tweet_id"] for video in VideoRepository._sort_search_videos(videos, hits, "popular")] == ["b", "c", "a", "d"]


@pytest.mark.parametrize("score", [None, float("nan"), -1])
def test_invalid_hybrid_score_is_an_explicit_provider_failure(score):
    with pytest.raises(SearchUnavailable, match="Invalid hybrid"):
        VideoRepository._sort_search_videos([{"tweet_id": "a"}], [{"tweet_id": "a", "score": score}], "relevance")


def test_ranked_search_pool_is_fixed_across_pages_modes_and_alias_budget(monkeypatch):
    async def run():
        repo = VideoRepository()
        monkeypatch.setattr(repo, "_alias_queries", AsyncMock(return_value=["q", "alias"]))
        monkeypatch.setattr(settings, "search_max_candidates", 6)
        hits = [{"tweet_id": str(i), "score": 3 - i} for i in range(3)]
        candidates = AsyncMock(return_value=hits)
        monkeypatch.setattr(search_service, "alias_candidates", candidates)
        monkeypatch.setattr(repo, "_hydrate_hits", AsyncMock(return_value=[
            {"tweet_id": str(i), "timestamp": i + 1, "views": i + 1} for i in range(3)
        ]))
        for sort in ("relevance", "newest", "popular"):
            first = await repo.search_videos("q", page=1, limit=2, sort=sort)
            second = await repo.search_videos("q", page=2, limit=2, sort=sort)
            assert first["has_more"] and not second["has_more"]
            assert first["candidate_limit"] == second["candidate_limit"] == 3
            assert not {v["tweet_id"] for v in first["videos"]} & {v["tweet_id"] for v in second["videos"]}
            assert first["total"] == second["total"] == 3
        assert all(call.args == (["q", "alias"], 3, None) for call in candidates.call_args_list)
    asyncio.run(run())


def test_filter_input_validation_and_http_vocabulary_contract(monkeypatch):
    from app.search_filters import SearchFilters
    fields = SearchFilters(people=["  Ada   Lovelace ", "ada lovelace"], program=["Cafe\u0301"])
    assert fields.active() == {"people": ["Ada Lovelace"], "program": ["Caf\u00e9"]}
    for invalid in ({"unknown": ["x"]}, {"people": "x"}, {"people": [" "]},
                    {"sport": ["-"]}, {"program": ["x"] * 6}, {"people": ["x" * 101]}):
        with pytest.raises(ValidationError):
            SearchFilters.model_validate(invalid)
    assert VideoQuery(page=1, limit=12, filters={"sport": ["Football"]}).query == ""
    with pytest.raises(ValidationError):
        VideoQuery(page=1, limit=12, query="", filters={})
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[routes.check_rate_limit] = lambda: "ok"
    repo = SimpleNamespace(
        get_filter_vocabulary=AsyncMock(return_value={
            "field": "people", "items": [{"value": "Ada", "count": 2}], "total": 1, "has_more": False,
        }),
    )
    monkeypatch.setattr(routes, "get_video_repository", AsyncMock(return_value=repo))
    with TestClient(app) as http:
        assert http.post("/api/videos", json={
            "query": "q", "page": 1, "limit": 12, "filters": {"unknown": ["x"]},
        }).status_code == 422
        response = http.get("/api/filter-vocabulary?field=people&q=Ad&page=2&limit=10")
        assert response.status_code == 200 and response.json()["items"][0]["count"] == 2
        repo.get_filter_vocabulary.assert_awaited_once_with("people", "Ad", 2, 10)
        assert http.get("/api/filter-vocabulary?field=tags").status_code == 422
        assert http.get("/api/filter-vocabulary?field=people&limit=51").status_code == 422
        repo.get_filter_vocabulary.side_effect = AutoReconnect("offline")
        assert http.get("/api/filter-vocabulary?field=people").status_code == 503


def test_qdrant_filters_cover_every_prefetch_and_incomplete_payloads_refuse_query(monkeypatch):
    async def run():
        client = SimpleNamespace(query_points=AsyncMock(return_value=QueryResponse(points=[])))
        monkeypatch.setattr(qdrant_store, "client", client)
        monkeypatch.setattr(qdrant_store, "ready", True)
        ready = AsyncMock(return_value=True)
        monkeypatch.setattr(qdrant_store, "filters_ready", ready)
        filters = {"people": ["ada", "alias"], "program": ["show"], "sport": ["football"]}
        await SearchService().alias_candidates(["q", "alias"], 20, "9", filters=filters)
        options = client.query_points.call_args.kwargs
        assert len(options["prefetch"]) == 4
        assert all(prefetch.filter == options["query_filter"] for prefetch in options["prefetch"])
        conditions = {condition.key: condition.match for condition in options["query_filter"].must}
        assert conditions["filter_people"].any == ["ada", "alias"]
        assert conditions["filter_program"].any == ["show"]
        assert conditions["filter_sport"].any == ["football"]
        assert options["query_filter"].must_not[0].match.value == "9"
        ready.return_value = False
        client.query_points.reset_mock()
        with pytest.raises(SearchUnavailable, match="backfill"):
            await SearchService().candidates("q", 20, filters=filters)
        client.query_points.assert_not_awaited()
    asyncio.run(run())


def test_filter_vocabulary_alias_counts_prefix_paging_and_cache(monkeypatch):
    async def run():
        repo = VideoRepository()
        documents = AsyncMock(return_value=[
            {"tweet_id": "1", "people": ["Ada", "Alias"], "program": "Show A"},
            {"tweet_id": "2", "people": ["Alias"], "program": ["Show B"]},
        ])
        monkeypatch.setattr(repo, "_public_filter_documents", documents)
        repo._db = {"people_alias": SimpleNamespace(find=lambda *args: SimpleNamespace(
            to_list=AsyncMock(return_value=[{"canonical_name": "Ada", "names": ["ada", "alias"]}]),
        ))}
        people = await repo.get_filter_vocabulary("people", "ali")
        assert people["items"] == [{"value": "Ada", "count": 2}]
        first = await repo.get_filter_vocabulary("program", "show", limit=1)
        second = await repo.get_filter_vocabulary("program", "show", page=2, limit=1)
        assert first["items"] == [{"value": "Show A", "count": 1}] and first["has_more"]
        assert second["items"] == [{"value": "Show B", "count": 1}] and not second["has_more"]
        documents.assert_awaited_once()
    asyncio.run(run())


def test_filter_candidates_match_normalized_labels_without_joining_all_tweets():
    async def run():
        repo = VideoRepository()
        pipelines = []
        aggregate_options = []
        docs = [
            {"tweet_id": "1", "people": ["Alias"], "program": "Cafe\u0301", "sport": ["Football"]},
            {"tweet_id": "1", "people": ["Other"], "program": ["Other"]},
            {"tweet_id": "2", "people": ["Ada"], "program": ["Other"], "sport": ["Football"]},
            {"tweet_id": "3", "people": ["Adaline"], "program": ["Caf\u00e9"], "sport": ["Football"]},
            {"tweet_id": "4", "people": ["Alias"], "program": ["Show   A"], "sport": ["Football"]},
        ]
        async def rows():
            for doc in docs:
                yield doc
        def aggregate(pipeline, **kwargs):
            pipelines.append(pipeline)
            aggregate_options.append(kwargs)
            return rows()
        repo._db = {settings.mongo_annotation_collection: SimpleNamespace(aggregate=aggregate)}
        result = await repo._filter_candidate_ids({
            "people": ["ada", "alias"], "program": ["caf\u00e9", "show a"], "sport": ["football"],
        })
        assert result == ["1", "4"]
        assert all("$lookup" not in stage for stage in pipelines[0])
        match = pipelines[0][0]["$match"]
        assert match["program"]["$in"][0] == "caf\u00e9"
        assert match["people"]["$in"][:2] == ["ada", "alias"]
        assert any(
            isinstance(value, re.Pattern) and value.fullmatch("Show   A")
            for value in match["program"]["$in"]
        )
        assert aggregate_options[0]["collation"] == {
            "locale": "en", "strength": 1, "normalization": True,
        }
    asyncio.run(run())


def test_mongo_filter_intersection_aliases_precede_count_sort_and_paging(monkeypatch):
    from app.search_filters import SearchFilters
    async def run():
        repo = VideoRepository()
        aliases = SimpleNamespace(find_one=AsyncMock(return_value={"names": ["ada", "alias"]}))
        pipelines = []
        def aggregate(pipeline, **kwargs):
            pipelines.append(pipeline)
            return SimpleNamespace(to_list=AsyncMock(return_value=[
                {"videos": [{"_id": "1"}], "count": [{"total": 1}], "invalid_metrics": []},
            ]))
        repo._db = {"people_alias": aliases, settings.mongo_annotation_collection: SimpleNamespace(aggregate=aggregate)}
        monkeypatch.setattr(repo, "_filter_candidate_ids", AsyncMock(return_value=["1"]))
        hydrate = AsyncMock(return_value=[{
            "tweet_id": "1", "people": ["Alias"], "program": ["Caf\u00e9"], "sport": ["Football"],
        }])
        monkeypatch.setattr(repo, "_hydrate_hits", hydrate)
        filters = SearchFilters(people=["Ada"], program=["Caf\u00e9"], sport=["Football"])
        expanded = await repo._expand_filters(filters.active())
        assert expanded == {"people": ["ada", "alias"], "program": ["caf\u00e9"], "sport": ["football"]}
        aliases.find_one.assert_awaited_once()
        for sort in ("relevance", "newest", "popular"):
            result = await repo.search_videos("", page=2, limit=1, sort=sort, filters=filters)
            pipeline = pipelines[-1]
            assert pipeline[0]["$match"]["tweet_id"]["$in"] == ["1"]
            assert "$or" not in pipeline[0]["$match"]
            assert pipeline[-1]["$facet"]["videos"][1:3] == [{"$skip": 1}, {"$limit": 1}]
            assert result["total"] == 1 and not result["fallback_used"]
            assert [video["tweet_id"] for video in result["videos"]] == ["1"]
        hydrate.return_value = [{"tweet_id": "1", "people": ["Adaline"]}]
        changed = await repo.search_videos("", filters=filters)
        assert changed["videos"] == []
    asyncio.run(run())


def test_filter_readiness_requires_typed_indexes_and_complete_active_coverage():
    async def run():
        schema = {
            f"filter_{field}": SimpleNamespace(data_type=models.PayloadSchemaType.KEYWORD)
            for field in ("people", "program", "sport")
        }
        schema["filter_schema_version"] = SimpleNamespace(data_type=models.PayloadSchemaType.INTEGER)
        client = SimpleNamespace(
            get_collection=AsyncMock(return_value=SimpleNamespace(payload_schema=schema)),
            count=AsyncMock(side_effect=[SimpleNamespace(count=3), SimpleNamespace(count=2)]),
        )
        store = QdrantStore()
        store.client = client
        missing = schema.pop("filter_sport")
        assert not await store.filters_ready()
        client.count.assert_not_awaited()
        schema["filter_sport"] = SimpleNamespace(data_type=models.PayloadSchemaType.TEXT)
        assert not await store.filters_ready()
        client.count.assert_not_awaited()
        schema["filter_sport"] = missing
        assert not await store.filters_ready()
        calls = client.count.call_args_list
        assert all(call.kwargs["exact"] for call in calls)
        assert [condition.key for condition in calls[0].kwargs["count_filter"].must] == ["is_deleted"]
        assert [condition.key for condition in calls[1].kwargs["count_filter"].must] == [
            "is_deleted", "filter_schema_version",
        ]
        client.count.side_effect = [SimpleNamespace(count=3), SimpleNamespace(count=3)]
        assert await store.filters_ready()
    asyncio.run(run())


def test_filtered_qdrant_paging_sorts_and_hydration_keep_exact_labels(monkeypatch):
    from app.search_filters import SearchFilters
    async def run():
        repo = VideoRepository()
        monkeypatch.setattr(repo, "_expand_filters", AsyncMock(return_value={"people": ["ada"]}))
        monkeypatch.setattr(repo, "_alias_queries", AsyncMock(return_value=["q"]))
        hits = [{"tweet_id": str(i), "score": 1} for i in range(1, 5)]
        candidates = AsyncMock(return_value=hits)
        monkeypatch.setattr(search_service, "candidates", candidates)
        monkeypatch.setattr(repo, "_hydrate_hits", AsyncMock(return_value=[
            {"tweet_id": str(i), "people": ["Ada" if i < 4 else "Adaline"], "timestamp": i, "views": i}
            for i in range(1, 5)
        ]))
        for sort in ("relevance", "newest", "popular"):
            first = await repo.search_videos("q", limit=2, sort=sort, filters=SearchFilters(people=["Ada"]))
            second = await repo.search_videos("q", page=2, limit=2, sort=sort, filters=SearchFilters(people=["Ada"]))
            assert first["total"] == second["total"] == 3
            assert first["has_more"] and not second["has_more"]
            assert {video["tweet_id"] for video in first["videos"] + second["videos"]} == {"1", "2", "3"}
            assert not {video["tweet_id"] for video in first["videos"]} & {video["tweet_id"] for video in second["videos"]}
        assert all(call.kwargs["filters"] == {"people": ["ada"]} for call in candidates.call_args_list)
    asyncio.run(run())
