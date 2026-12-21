import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError
from qdrant_client import models

from app.config import settings
from app.people_aliases import AliasFields, PeopleAliasService
from app.qdrant_store import SearchUnavailable, qdrant_store
from app.repository import VideoRepository
from app.search import search_service


def test_alias_names_are_normalized_and_limits_preserved():
    fields = AliasFields(canonical_name=" Real  name ", aliases=[" Stage name ", "stage name", "Real name"])
    assert fields.canonical_name == "Real name" and fields.aliases == ["Stage name"]
    for values in ([], ["-"], ["Real name"], ["x" * 101], [str(i) for i in range(26)]):
        with pytest.raises(ValidationError):
            AliasFields(canonical_name="Real name", aliases=values)


def test_lookup_expands_both_directions_but_not_substrings():
    async def run():
        group = {"canonical_name": "Seyfi Dursuno\u011flu", "aliases": ["Huysuz Virjin"]}
        lookup = SimpleNamespace(find_one=AsyncMock(return_value=group))
        service = PeopleAliasService({"people_alias": lookup})
        assert await service.expand("huysuz virjin") == ["huysuz virjin", "Seyfi Dursuno\u011flu"]
        assert lookup.find_one.call_args.args == ({"names": "huysuz virjin"},)
        assert await service.expand("Seyfi Dursuno\u011flu") == ["Seyfi Dursuno\u011flu", "Huysuz Virjin"]
        lookup.find_one.return_value = None
        assert await service.expand("huysuz virjin komik") == ["huysuz virjin komik"]
    asyncio.run(run())


@pytest.mark.parametrize(("query", "canonical"), [
    ("Real  name", "Real name"),
    ("STRASSE", "Stra\u00dfe"),
    ("Cafe\u0301", "Caf\u00e9"),
])
def test_normalized_lookup_keeps_stored_label_for_keyword_fallback(query, canonical):
    async def run():
        lookup = SimpleNamespace(find_one=AsyncMock(return_value={
            "canonical_name": canonical, "aliases": ["Stage name"],
        }))
        queries = await PeopleAliasService({"people_alias": lookup}).expand(query)
        assert queries[0] == query
        assert canonical in queries
        assert "Stage name" in queries
    asyncio.run(run())


def test_expanded_qdrant_query_uses_all_names_and_existing_filters(monkeypatch):
    async def run():
        client = SimpleNamespace(query_points=AsyncMock(return_value=SimpleNamespace(points=[
            models.ScoredPoint(id=2, version=1, score=0.5, payload={"tweet_id": "two"}),
            models.ScoredPoint(id=1, version=1, score=0.5, payload={"tweet_id": "one"}),
        ])))
        monkeypatch.setattr(qdrant_store, "client", client)
        monkeypatch.setattr(qdrant_store, "ready", True)
        hits = await search_service.alias_candidates(["Huysuz Virjin", "Seyfi Dursuno\u011flu"], 21, "excluded")
        request = client.query_points.call_args.kwargs
        assert len(request["prefetch"]) == 4
        assert [prefetch.query.text for prefetch in request["prefetch"]] == [
            "query: Huysuz Virjin", "Huysuz Virjin", "query: Seyfi Dursuno\u011flu", "Seyfi Dursuno\u011flu",
        ]
        assert request["query_filter"].must_not[0].match.value == "excluded"
        assert all(prefetch.limit == 21 for prefetch in request["prefetch"])
        assert [hit["tweet_id"] for hit in hits] == ["one", "two"]
        monkeypatch.setattr(settings, "search_max_candidates", 30)
        with pytest.raises(SearchUnavailable, match="budget"):
            await search_service.alias_candidates(["one", "two"], 21)
    asyncio.run(run())


def test_alias_search_pagination_and_fallback_keep_same_expansion(monkeypatch):
    async def run():
        repo = VideoRepository()
        lookup = SimpleNamespace(find_one=AsyncMock(return_value={
            "canonical_name": "Real name", "aliases": ["Stage name"],
        }))
        repo._db = {"people_alias": lookup}
        hits = [{"tweet_id": str(i), "score": 8 - i} for i in range(8)]
        candidates = AsyncMock(return_value=hits)
        monkeypatch.setattr(search_service, "alias_candidates", candidates)
        monkeypatch.setattr(repo, "_hydrate_hits", AsyncMock(side_effect=lambda values: values))
        result = await repo.search_videos("Stage name", page=2, limit=3)
        assert [video["tweet_id"] for video in result["videos"]] == ["3", "4", "5"]
        assert result["has_more"] and not result["fallback_used"]
        assert candidates.call_args.args == (["Stage name", "Real name"], 500, None)
        candidates.side_effect = SearchUnavailable("offline")
        fallback = AsyncMock(return_value={"videos": [], "fallback_used": True})
        monkeypatch.setattr(repo, "_keyword_search", fallback)
        assert (await repo.search_videos("Stage name"))["fallback_used"]
        assert fallback.call_args.kwargs["queries"] == ["Stage name", "Real name"]
    asyncio.run(run())
