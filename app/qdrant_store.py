import asyncio
import logging
from typing import Awaitable, Callable, Optional, TypeVar

from qdrant_client import AsyncQdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from app.config import settings
from app.search_filters import FILTER_FIELDS, FILTER_SCHEMA_VERSION
from app.search_text import DENSE_MODEL, DENSE_SIZE, SPARSE_MODEL

logger = logging.getLogger(__name__)
T = TypeVar("T")


class SearchUnavailable(RuntimeError):
    pass


class QdrantStore:
    def __init__(self):
        self.client: Optional[AsyncQdrantClient] = None
        self.ready = False
        self.alias_target: Optional[str] = None

    async def connect(self):
        if self.client is not None:
            return
        if not settings.qdrant_cluster_endpoint or not settings.qdrant_api_key:
            raise SearchUnavailable("Qdrant endpoint/API key not configured")
        self.client = AsyncQdrantClient(
            url=settings.qdrant_cluster_endpoint,
            api_key=settings.qdrant_api_key,
            cloud_inference=True,
            timeout=settings.qdrant_timeout_seconds,
        )

    def get_client(self) -> AsyncQdrantClient:
        if self.client is None:
            raise SearchUnavailable("Qdrant client not initialized")
        return self.client

    async def call(self, operation: Callable[[], Awaitable[T]]) -> T:
        for attempt in range(3):
            try:
                return await operation()
            except UnexpectedResponse as exc:
                transient = exc.status_code in {408, 429, 500, 502, 503, 504}
                if transient and attempt < 2:
                    logger.warning("Qdrant transient failure status=%s retry=%s", exc.status_code, attempt + 1)
                    await asyncio.sleep(0.5 * (2 ** attempt))
                    continue
                inference_failure = (
                    exc.status_code in {400, 422}
                    and b"inference" in exc.content.lower()
                )
                if transient or inference_failure or exc.status_code in {401, 403, 404}:
                    self.ready = False
                    raise SearchUnavailable(f"Qdrant request unavailable (HTTP {exc.status_code})") from exc
                raise
            except (ResponseHandlingException, TimeoutError, OSError) as exc:
                if attempt == 2:
                    self.ready = False
                    raise SearchUnavailable("Qdrant transport unavailable") from exc
                logger.warning("Qdrant transport failure retry=%s", attempt + 1)
                await asyncio.sleep(0.5 * (2 ** attempt))
        raise AssertionError("Unreachable retry state")

    @staticmethod
    def dense_document(text: str, *, query: bool = False) -> models.Document:
        return models.Document(
            text=f"{'query' if query else 'passage'}: {text}",
            model=DENSE_MODEL,
        )

    @staticmethod
    def sparse_document(text: str) -> models.Document:
        return models.Document(text=text, model=SPARSE_MODEL, options={"language": "turkish"})

    async def ensure_collection(self):
        client = self.get_client()
        name = settings.qdrant_versioned_collection
        if not await self.call(lambda: client.collection_exists(name)):
            try:
                await self.call(lambda: client.create_collection(
                    collection_name=name,
                    vectors_config={"dense": models.VectorParams(size=DENSE_SIZE, distance=models.Distance.COSINE)},
                    sparse_vectors_config={"sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)},
                ))
            except UnexpectedResponse as exc:
                if exc.status_code != 409:
                    raise
        info = await self.call(lambda: client.get_collection(name))
        vectors = info.config.params.vectors
        sparse = info.config.params.sparse_vectors or {}
        if (not isinstance(vectors, dict) or set(vectors) != {"dense"}
                or vectors["dense"].size != DENSE_SIZE
                or vectors["dense"].distance != models.Distance.COSINE
                or "sparse" not in sparse or sparse["sparse"].modifier != models.Modifier.IDF):
            raise ValueError(f"Incompatible Qdrant schema for {name}; use a new schema version")
        for field in ("tweet_id", "content_hash", "annotation_id", "overview_id"):
            await self.call(lambda field=field: client.create_payload_index(
                name, field_name=field, field_schema=models.PayloadSchemaType.KEYWORD, wait=True,
            ))
        await self.call(lambda: client.create_payload_index(
            name, field_name="is_deleted", field_schema=models.PayloadSchemaType.BOOL, wait=True,
        ))
        await self.ensure_filter_indexes(name)
        await self.refresh_ready()

    async def ensure_filter_indexes(self, name: str):
        client = self.get_client()
        for field in FILTER_FIELDS:
            await self.call(lambda field=field: client.create_payload_index(
                name, field_name=f"filter_{field}", field_schema=models.PayloadSchemaType.KEYWORD, wait=True,
            ))
        await self.call(lambda: client.create_payload_index(
            name, field_name="filter_schema_version", field_schema=models.PayloadSchemaType.INTEGER, wait=True,
        ))

    async def filters_ready(self) -> bool:
        client = self.get_client()
        info = await self.call(lambda: client.get_collection(settings.qdrant_collection))
        schema = info.payload_schema or {}
        if (any(f"filter_{field}" not in schema
                or schema[f"filter_{field}"].data_type != models.PayloadSchemaType.KEYWORD
                for field in FILTER_FIELDS)
                or "filter_schema_version" not in schema
                or schema["filter_schema_version"].data_type != models.PayloadSchemaType.INTEGER):
            return False
        active = models.FieldCondition(key="is_deleted", match=models.MatchValue(value=False))
        marked = models.FieldCondition(
            key="filter_schema_version", match=models.MatchValue(value=FILTER_SCHEMA_VERSION),
        )
        total, ready = await asyncio.gather(
            self.call(lambda: client.count(
                settings.qdrant_collection, count_filter=models.Filter(must=[active]), exact=True,
            )),
            self.call(lambda: client.count(
                settings.qdrant_collection, count_filter=models.Filter(must=[active, marked]), exact=True,
            )),
        )
        return total.count == ready.count

    async def refresh_ready(self):
        aliases = await self.call(lambda: self.get_client().get_aliases())
        self.alias_target = next(
            (alias.collection_name for alias in aliases.aliases
             if alias.alias_name == settings.qdrant_collection),
            None,
        )
        self.ready = self.alias_target == settings.qdrant_versioned_collection
        return self.ready

    @property
    def alias_version_mismatch(self) -> bool:
        """The served alias exists but points at a collection this deployment does not embed for."""
        return self.alias_target is not None and self.alias_target != settings.qdrant_versioned_collection

    async def publish_alias(self):
        client = self.get_client()
        aliases = await self.call(lambda: client.get_aliases())
        actions = []
        if any(alias.alias_name == settings.qdrant_collection for alias in aliases.aliases):
            actions.append(models.DeleteAliasOperation(
                delete_alias=models.DeleteAlias(alias_name=settings.qdrant_collection),
            ))
        actions.append(models.CreateAliasOperation(create_alias=models.CreateAlias(
            alias_name=settings.qdrant_collection,
            collection_name=settings.qdrant_versioned_collection,
        )))
        await self.call(lambda: client.update_collection_aliases(actions))
        self.alias_target = settings.qdrant_versioned_collection
        self.ready = True

    async def close(self):
        if self.client is not None:
            await self.client.close()
        self.client = None
        self.ready = False
        self.alias_target = None


qdrant_store = QdrantStore()
