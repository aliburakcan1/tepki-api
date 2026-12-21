import logging
from typing import Any, Dict, List, Optional

from qdrant_client import models

from app.config import settings
from app.qdrant_store import SearchUnavailable, qdrant_store

logger = logging.getLogger(__name__)


class SearchService:
    @property
    def enabled(self) -> bool:
        return qdrant_store.ready

    async def connect(self):
        await qdrant_store.connect()
        await qdrant_store.refresh_ready()

    async def candidates(
        self, query: str, depth: int, exclude_tweet_id: Optional[str] = None,
        filters: Optional[Dict[str, List[str]]] = None,
    ) -> List[Dict[str, Any]]:
        return await self._query_candidates([query], depth, exclude_tweet_id, filters)

    async def alias_candidates(
        self, queries: List[str], depth: int, exclude_tweet_id: Optional[str] = None,
        filters: Optional[Dict[str, List[str]]] = None,
    ) -> List[Dict[str, Any]]:
        if depth * len(queries) > settings.search_max_candidates:
            raise SearchUnavailable("Expanded search candidate budget exceeded")
        return await self._query_candidates(queries, depth, exclude_tweet_id, filters)

    async def _query_candidates(
        self, queries: List[str], depth: int, exclude_tweet_id: Optional[str],
        filters: Optional[Dict[str, List[str]]] = None,
    ) -> List[Dict[str, Any]]:
        if not self.enabled:
            await qdrant_store.refresh_ready()
        if not self.enabled:
            raise SearchUnavailable("Qdrant index has not passed initial reconciliation")
        if filters and not await qdrant_store.filters_ready():
            raise SearchUnavailable("Filtered Qdrant payloads need operator backfill")
        conditions = [models.FieldCondition(key="is_deleted", match=models.MatchValue(value=False))]
        conditions.extend(
            models.FieldCondition(key=f"filter_{field}", match=models.MatchAny(any=values))
            for field, values in (filters or {}).items()
        )
        excluded = []
        if exclude_tweet_id:
            excluded.append(models.FieldCondition(
                key="tweet_id", match=models.MatchValue(value=exclude_tweet_id),
            ))
        query_filter = models.Filter(must=conditions, must_not=excluded)
        client = qdrant_store.get_client()
        response = await qdrant_store.call(lambda: client.query_points(
            collection_name=settings.qdrant_collection,
            prefetch=[
                prefetch for query in queries for prefetch in (
                    models.Prefetch(
                        query=qdrant_store.dense_document(query, query=True),
                        using="dense", limit=depth, filter=query_filter,
                    ),
                    models.Prefetch(
                        query=qdrant_store.sparse_document(query),
                        using="sparse", limit=depth, filter=query_filter,
                    ),
                )
            ],
            query=models.RrfQuery(rrf=models.Rrf(k=60)),
            query_filter=query_filter,
            limit=depth,
            with_payload=["tweet_id"],
        ))
        points = sorted(response.points, key=lambda hit: (-hit.score, str(hit.id)))
        return [
            {"tweet_id": str(hit.payload["tweet_id"]), "score": hit.score}
            for hit in points if hit.payload and hit.payload.get("tweet_id")
        ]


search_service = SearchService()
