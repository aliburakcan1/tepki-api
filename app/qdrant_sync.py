"""MongoDB → Qdrant synchronisation.

Each environment owns its served alias (tepki-videos-<env>), and exactly one worker per
environment (the lease holder) writes it from that environment's database. Steady state is a MongoDB change stream: affected tweet IDs are
re-read from MongoDB and written through the served alias. A single-pass full reconcile runs
on bootstrap, after resume-token loss, and every QDRANT_FULL_RECONCILE_INTERVAL_SECONDS.
"""

import asyncio
import logging
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple
from uuid import uuid4

from pymongo import ReturnDocument
from pymongo.errors import DuplicateKeyError, OperationFailure
from qdrant_client import models

from app.config import settings
from app.qdrant_store import qdrant_store
from app.search_text import OVERVIEW_FIELDS, TEXT_FIELDS, content_hash, point_id, prepare_search_text
from app.search_filters import FILTER_FIELDS, filter_payload

logger = logging.getLogger(__name__)

LEASE_TTL = timedelta(minutes=5)
LEASE_RENEW_SECONDS = 60
ALIAS_CHECK_SECONDS = 10
FLUSH_SECONDS = 1.0
IDLE_TOKEN_SAVE_SECONDS = 30
SCROLL_PAGE_SIZE = 1000
DELETE_CHUNK_SIZE = 1000
# InvalidResumeToken, ChangeStreamFatalError, ChangeStreamHistoryLost
RESUME_FAILURE_CODES = {260, 280, 286}


MASS_DELETE_MIN_POINTS = 1000
MASS_DELETE_RATIO = 2


class SchemaMismatch(RuntimeError):
    """The served alias does not point at the collection this deployment embeds for."""


class MassDeletionRefused(RuntimeError):
    """A full reconcile would delete most of an index that this database did not produce."""


class QdrantSync:
    def __init__(self):
        self.db: Optional[Any] = None
        self.task: Optional[asyncio.Task] = None
        self.owner = str(uuid4())
        self.lock = asyncio.Lock()
        self.initialized = False
        self.role = "idle"
        self.paused_reason: Optional[str] = None
        self.last_result: Dict[str, Any] = {}
        self.last_success_at: Optional[float] = None
        self.last_full_reconcile_at: Optional[float] = None
        self.last_event_sync_at: Optional[float] = None
        self.events_synced = 0
        self._held_lease: Optional[str] = None
        self._last_renew = 0.0

    @property
    def enabled(self) -> bool:
        return qdrant_store.client is not None

    async def initialize(self, database):
        self.db = database
        await qdrant_store.connect()
        if settings.qdrant_sync_enabled:
            await qdrant_store.ensure_collection()
        else:
            # Readers never create collections, indexes or aliases.
            await qdrant_store.refresh_ready()
        self.initialized = True

    def _database(self):
        if self.db is None:
            raise RuntimeError("Qdrant sync database not initialized")
        return self.db

    # ------------------------------------------------------------------ lease

    def _lease_collection(self):
        return self._database()["_qdrant_sync_leases"]

    async def _acquire_lease(self, key: Optional[str] = None) -> bool:
        key = key or settings.qdrant_collection
        now = datetime.now(timezone.utc)
        try:
            lease = await self._lease_collection().find_one_and_update(
                {"_id": key, "$or": [{"expires_at": {"$lte": now}}, {"owner": self.owner}]},
                {"$set": {"owner": self.owner, "expires_at": now + LEASE_TTL}},
                upsert=True, return_document=ReturnDocument.AFTER,
            )
        except DuplicateKeyError:
            logger.info("Qdrant sync lease %s already owned by another worker", key)
            return False
        if lease is None:
            return False
        self._held_lease = key
        self._last_renew = time.monotonic()
        return True

    async def _renew_lease(self):
        key = self._held_lease or settings.qdrant_collection
        now = datetime.now(timezone.utc)
        result = await self._lease_collection().update_one(
            {"_id": key, "owner": self.owner, "expires_at": {"$gt": now}},
            {"$set": {"expires_at": now + LEASE_TTL}},
        )
        if result.matched_count != 1:
            self._held_lease = None
            raise RuntimeError("Qdrant sync lease lost")
        self._last_renew = time.monotonic()

    async def _maybe_renew(self):
        if self._held_lease and time.monotonic() - self._last_renew >= LEASE_RENEW_SECONDS:
            await self._renew_lease()

    async def _release_lease(self):
        key, self._held_lease = self._held_lease, None
        if key is not None:
            await self._lease_collection().delete_one({"_id": key, "owner": self.owner})

    # ------------------------------------------------------------------ state

    def _state_collection(self):
        return self._database()["_qdrant_sync_state"]

    async def _load_state(self) -> Dict[str, Any]:
        return await self._state_collection().find_one({"_id": settings.qdrant_collection}) or {}

    async def _save_token(self, token):
        """Advance the resume token; refuses if a different schema version has claimed the alias."""
        try:
            await self._state_collection().update_one(
                {"_id": settings.qdrant_collection,
                 "schema_version": {"$in": [settings.qdrant_schema_version, None]}},
                {"$set": {
                    "resume_token": token, "updated_at": time.time(),
                    "schema_version": settings.qdrant_schema_version,
                }},
                upsert=True,
            )
        except DuplicateKeyError as exc:
            raise SchemaMismatch("Qdrant sync state is owned by another schema version") from exc

    async def _claim_state(self, token):
        fields: Dict[str, Any] = {
            "updated_at": time.time(),
            "last_full_reconcile_at": self.last_full_reconcile_at,
            "schema_version": settings.qdrant_schema_version,
            "collection": settings.qdrant_versioned_collection,
        }
        update: Dict[str, Any] = {"$set": fields}
        if token is not None:
            fields["resume_token"] = token
        else:
            update["$unset"] = {"resume_token": ""}
        await self._state_collection().update_one({"_id": settings.qdrant_collection}, update, upsert=True)

    # ------------------------------------------------------------------ MongoDB source

    def _active_pipeline(self, ids: Optional[List[str]] = None):
        match: Dict[str, Any] = {"is_deleted": {"$ne": True}, "tweet_id": {"$type": "string", "$ne": ""}}
        if ids is not None:
            match["tweet_id"] = {"$in": ids}
        pipeline = [
            {"$match": match},
            {"$project": {field: 1 for field in ("tweet_id", *TEXT_FIELDS)}},
            {"$lookup": {
                "from": settings.mongo_tweet_collection,
                "localField": "tweet_id", "foreignField": "id", "as": "_active_tweet",
                "pipeline": [
                    {"$match": {"is_deleted": {"$ne": True}}},
                    {"$project": {"_id": 0, "id": 1}},
                    {"$limit": 1},
                ],
            }},
            {"$match": {"_active_tweet": {"$elemMatch": {"is_deleted": {"$ne": True}}}}},
            {"$unset": "_active_tweet"},
            {"$lookup": {
                "from": settings.mongo_overview_collection,
                "localField": "tweet_id", "foreignField": "tweet_id", "as": "_overview",
                "pipeline": [{"$project": {field: 1 for field in OVERVIEW_FIELDS}}, {"$limit": 1}],
            }},
        ]
        if ids is None:
            pipeline.insert(0, {"$sort": {"_id": 1}})
        else:
            pipeline.append({"$sort": {"_id": 1}})
        return pipeline

    async def _active_batches(self, ids: Optional[List[str]] = None):
        collection = self._database()[settings.mongo_annotation_collection]
        cursor = collection.aggregate(
            self._active_pipeline(ids), allowDiskUse=True,
            batchSize=settings.qdrant_batch_size,
        )
        batch = {}
        seen_ids = set()
        async for annotation in cursor:
            tweet_id = annotation["tweet_id"]
            if tweet_id in seen_ids:
                continue
            seen_ids.add(tweet_id)
            if not self._search_text(annotation):
                continue
            batch[tweet_id] = annotation
            if len(batch) >= settings.qdrant_batch_size:
                yield batch
                batch = {}
        if batch:
            yield batch

    # ------------------------------------------------------------------ Qdrant writes

    def _served_collection(self) -> str:
        """Point operations on the served index always use the alias name."""
        if not qdrant_store.ready:
            raise SchemaMismatch(
                f"Alias {settings.qdrant_collection} points to {qdrant_store.alias_target!r}, "
                f"this deployment embeds for {settings.qdrant_versioned_collection}"
            )
        return settings.qdrant_collection

    @staticmethod
    def _require_writer():
        if not settings.qdrant_sync_enabled:
            raise PermissionError(
                f"QDRANT_SYNC_ENABLED=false: APP_ENV={settings.app_env} does not write {settings.qdrant_collection}"
            )

    @staticmethod
    def _overview(annotation: Dict[str, Any]) -> Dict[str, Any]:
        joined = annotation.get("_overview")
        return joined[0] if joined else {}

    @classmethod
    def _search_text(cls, annotation: Dict[str, Any]) -> str:
        return prepare_search_text(annotation, cls._overview(annotation))

    def _payload(self, tweet_id: str, annotation: Dict[str, Any]) -> Dict[str, Any]:
        text = self._search_text(annotation)
        payload = {
            "tweet_id": tweet_id, "search_text": text, "is_deleted": False,
            "content_hash": content_hash(text, settings.qdrant_schema_version),
            "embedding_schema_version": settings.qdrant_schema_version,
        }
        payload.update(filter_payload(annotation))
        if annotation.get("_id") is not None:
            payload["annotation_id"] = str(annotation["_id"])
        overview_id = self._overview(annotation).get("_id")
        if overview_id is not None:
            payload["overview_id"] = str(overview_id)
        return payload

    def _plan(
        self, annotations: Dict[str, Any], existing: Dict[str, Dict[str, Any]], force: bool = False,
    ) -> Tuple[List[models.PointStruct], List[models.SetPayloadOperation]]:
        points = []
        payload_updates = []
        for tid, annotation in annotations.items():
            payload = self._payload(tid, annotation)
            current = existing.get(tid)
            if not force and current and current.get("content_hash") == payload["content_hash"]:
                updates = {
                    key: payload[key] for key in ("annotation_id", "overview_id")
                    if payload.get(key) and current.get(key) != payload[key]
                }
                updates.update({
                    key: value for key, value in filter_payload(annotation).items()
                    if current.get(key) != value
                })
                if updates:
                    payload_updates.append(models.SetPayloadOperation(set_payload=models.SetPayload(
                        payload=updates, points=[point_id(tid)],
                    )))
                continue
            text = payload["search_text"]
            points.append(models.PointStruct(
                id=point_id(tid),
                vector={
                    "dense": qdrant_store.dense_document(text),
                    "sparse": qdrant_store.sparse_document(text),
                },
                payload=payload,
            ))
        return points, payload_updates

    async def _apply(self, collection: str, points, payload_updates):
        client = qdrant_store.get_client()
        if points:
            try:
                await qdrant_store.call(lambda: client.upsert(collection, points=points, wait=True))
            except Exception:
                logger.exception("Qdrant batch unconfirmed tweet_ids=%s", [p.payload["tweet_id"] for p in points])
                raise
        if payload_updates:
            await qdrant_store.call(lambda: client.batch_update_points(
                collection, update_operations=payload_updates, wait=True,
            ))

    async def _retrieve(self, collection: str, tweet_ids: Iterable[str]) -> Dict[str, Dict[str, Any]]:
        by_point = {point_id(tid): tid for tid in tweet_ids}
        if not by_point:
            return {}
        records = await qdrant_store.call(lambda: qdrant_store.get_client().retrieve(
            collection, ids=list(by_point),
            with_payload=["content_hash", "annotation_id", "overview_id", "is_deleted", "filter_schema_version",
                          *[f"filter_{field}" for field in FILTER_FIELDS]], with_vectors=False,
        ))
        return {
            by_point[str(record.id)]: record.payload or {}
            for record in records if str(record.id) in by_point
        }

    async def _write_batch(
        self, annotations: Dict[str, Any], force: bool = False, collection: Optional[str] = None,
    ) -> int:
        collection = collection or self._served_collection()
        existing = await self._retrieve(collection, annotations)
        points, payload_updates = self._plan(annotations, existing, force)
        await self._apply(collection, points, payload_updates)
        return len(points)

    async def _delete_points(self, collection: str, ids: List[Any]):
        client = qdrant_store.get_client()
        for start in range(0, len(ids), DELETE_CHUNK_SIZE):
            chunk = ids[start:start + DELETE_CHUNK_SIZE]
            await qdrant_store.call(lambda chunk=chunk: client.delete(
                collection, points_selector=models.PointIdsList(points=chunk), wait=True,
            ))

    async def sync_tweet_ids(self, tweet_ids: Iterable[str]) -> Dict[str, int]:
        """Make the served index match MongoDB for exactly these tweets (idempotent)."""
        ids = sorted({str(tid) for tid in tweet_ids if tid})
        if not ids:
            return {"upserted": 0, "removed": 0}
        self._require_writer()
        async with self.lock:
            collection = self._served_collection()
            active: Dict[str, Any] = {}
            async for batch in self._active_batches(ids):
                active.update(batch)
            upserted = 0
            items = list(active.items())
            for start in range(0, len(items), settings.qdrant_batch_size):
                upserted += await self._write_batch(
                    dict(items[start:start + settings.qdrant_batch_size]), collection=collection,
                )
            gone = [tid for tid in ids if tid not in active]
            if gone:
                await self._delete_points(collection, [point_id(tid) for tid in gone])
        return {"upserted": upserted, "removed": len(gone)}

    async def _tweet_ids_for_documents(self, document_ids: Set[str]) -> Set[str]:
        """Resolve hard-deleted annotation/overview documents through their indexed IDs."""
        if not document_ids:
            return set()
        collection = self._served_collection()
        records, _ = await qdrant_store.call(lambda: qdrant_store.get_client().scroll(
            collection,
            scroll_filter=models.Filter(should=[models.FieldCondition(
                key=key, match=models.MatchAny(any=sorted(document_ids)),
            ) for key in ("annotation_id", "overview_id")]),
            limit=len(document_ids) * 2 + 10, with_payload=["tweet_id"], with_vectors=False,
        ))
        return {
            str(record.payload["tweet_id"]) for record in records
            if record.payload and record.payload.get("tweet_id")
        }

    # ------------------------------------------------------------------ full reconcile

    async def backfill_filters(self, apply: bool = False) -> Dict[str, Any]:
        """Explicit payload-only operation; dry runs never acquire/write a lease."""
        await qdrant_store.refresh_ready()
        collection = self._served_collection()
        if apply:
            self._require_writer()
            if not await self._acquire_lease():
                raise RuntimeError("Pause the active writer before filter backfill")
        try:
            async with self.lock:
                updates = []
                expected, found, missing, mismatched = 0, 0, 0, 0
                async for batch in self._active_batches():
                    if apply:
                        await self._maybe_renew()
                    current = await self._retrieve(collection, batch)
                    expected += len(batch)
                    for tid, annotation in batch.items():
                        stored = current.get(tid)
                        if not stored or stored.get("is_deleted") is not False:
                            missing += 1
                            continue
                        found += 1
                        if stored.get("content_hash") != self._payload(tid, annotation)["content_hash"]:
                            mismatched += 1
                        payload = filter_payload(annotation)
                        if any(stored.get(key) != value for key, value in payload.items()):
                            updates.append(models.SetPayloadOperation(set_payload=models.SetPayload(
                                payload=payload, points=[point_id(tid)],
                            )))
                count = await qdrant_store.call(lambda: qdrant_store.get_client().count(
                    collection, count_filter=models.Filter(must=[models.FieldCondition(
                        key="is_deleted", match=models.MatchValue(value=False),
                    )]), exact=True,
                ))
                result = {
                    "target": collection, "active_sources": expected, "payload_updates": len(updates),
                    "missing": missing, "mismatched": mismatched, "extra": count.count - found,
                    "applied": apply,
                }
                if apply:
                    if missing or mismatched or result["extra"]:
                        raise RuntimeError(f"Reconcile the index before payload-only backfill: {result}")
                    await qdrant_store.ensure_filter_indexes(collection)
                    for start in range(0, len(updates), settings.qdrant_batch_size):
                        await self._maybe_renew()
                        await self._apply(collection, [], updates[start:start + settings.qdrant_batch_size])
                    if not await qdrant_store.filters_ready():
                        raise RuntimeError("Filter backfill coverage verification failed")
                return result
        finally:
            if apply:
                await self._release_lease()

    async def _index_snapshot(self, collection: str) -> Tuple[Dict[str, Dict[str, Any]], List[Any]]:
        """One scroll of the whole index: {tweet_id: payload} plus points with no valid identity."""
        client = qdrant_store.get_client()
        index: Dict[str, Dict[str, Any]] = {}
        orphans: List[Any] = []
        offset = None
        while True:
            await self._maybe_renew()
            records, offset = await qdrant_store.call(lambda offset=offset: client.scroll(
                collection, offset=offset, limit=SCROLL_PAGE_SIZE,
                with_payload=["tweet_id", "content_hash", "annotation_id", "overview_id", "filter_schema_version",
                              *[f"filter_{field}" for field in FILTER_FIELDS]], with_vectors=False,
            ))
            for record in records:
                tid = (record.payload or {}).get("tweet_id")
                if tid and str(record.id) == point_id(str(tid)):
                    index[str(tid)] = record.payload
                else:
                    orphans.append(record.id)
            if offset is None:
                return index, orphans

    async def _guard_foreign_index(self, collection: str, indexed: int, allow_mass_delete: bool):
        """Refuse to reconcile an index far larger than this database before writing anything.

        Each environment owns its own alias; an index holding many more points than this
        database could ever produce was most likely built from another environment's data.
        """
        if allow_mass_delete or indexed <= MASS_DELETE_MIN_POINTS:
            return
        annotations = await self._database()[settings.mongo_annotation_collection].count_documents({})
        if indexed > MASS_DELETE_RATIO * max(annotations, 1):
            raise MassDeletionRefused(
                f"Refusing to reconcile {collection}: it holds {indexed} points but "
                f"{settings.atlas_database} has only {annotations} annotations. It looks like another "
                f"environment's index; rerun with --allow-mass-delete if this is intended."
            )

    async def _full_reconcile(
        self, force: bool = False, build: bool = False, allow_mass_delete: bool = False,
    ) -> Dict[str, Any]:
        await qdrant_store.refresh_ready()
        publish = build or qdrant_store.alias_target is None
        if publish:
            collection = settings.qdrant_versioned_collection
        else:
            collection = self._served_collection()
        logger.info("Qdrant full reconcile started target=%s build=%s force=%s", collection, publish, force)

        snapshot, orphans = await self._index_snapshot(collection)
        await self._guard_foreign_index(collection, len(snapshot) + len(orphans), allow_mass_delete)
        expected: Set[str] = set()
        written: Dict[str, str] = {}
        upserted = 0
        annotated = 0
        payload_backfilled = 0
        overviews = 0

        async def process(batch):
            nonlocal overviews
            overviews += sum(bool(self._overview(annotation)) for annotation in batch.values())
            existing = {tid: snapshot[tid] for tid in batch if tid in snapshot}
            points, payload_updates = self._plan(batch, existing, force)
            await self._apply(collection, points, payload_updates)
            return (
                {p.payload["tweet_id"]: p.payload["content_hash"] for p in points},
                sum("annotation_id" in update.set_payload.payload for update in payload_updates),
                len(payload_updates),
            )

        async def drain(tasks):
            nonlocal upserted, annotated, payload_backfilled
            for hashes, annotations, payloads in await asyncio.gather(*tasks):
                written.update(hashes)
                upserted += len(hashes)
                annotated += annotations
                payload_backfilled += payloads

        pending = []
        try:
            async for batch in self._active_batches():
                await self._maybe_renew()
                expected.update(batch)
                pending.append(asyncio.create_task(process(batch)))
                if len(pending) == 4:
                    await drain(pending)
                    pending = []
                    if len(expected) % (settings.qdrant_batch_size * 64) == 0:
                        logger.info("Qdrant reconcile progress processed=%s upserted=%s", len(expected), upserted)
            if pending:
                await drain(pending)
                pending = []
        finally:
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

        # Deletion is reached only after the entire source cursor succeeded.
        leftovers = [tid for tid in snapshot if tid not in expected]
        if leftovers:
            # A tweet may have become active after the cursor passed it; keep and refresh those.
            async for batch in self._active_batches(leftovers):
                hashes, annotations, payloads = await process(batch)
                written.update(hashes)
                upserted += len(hashes)
                annotated += annotations
                payload_backfilled += payloads
                expected.update(batch)
        stale = [point_id(tid) for tid in leftovers if tid not in expected] + orphans
        await self._delete_points(collection, stale)

        mismatched = 0
        written_ids = list(written)
        for start in range(0, len(written_ids), settings.qdrant_batch_size):
            await self._maybe_renew()
            chunk = written_ids[start:start + settings.qdrant_batch_size]
            current = await self._retrieve(collection, chunk)
            mismatched += sum((current.get(tid) or {}).get("content_hash") != written[tid] for tid in chunk)
        count = await qdrant_store.call(lambda: qdrant_store.get_client().count(collection, exact=True))

        result = {
            "expected": len(expected), "indexed": count.count, "mismatched": mismatched,
            "upserted": upserted, "annotation_id_backfilled": annotated, "deleted": len(stale),
            "payload_backfilled": payload_backfilled, "with_overview": overviews,
            "target": collection, "published_alias": publish,
        }
        if mismatched or count.count != len(expected):
            raise RuntimeError(f"Qdrant reconciliation verification failed: {result}")
        if publish:
            await self._maybe_renew()
            await qdrant_store.publish_alias()
        logger.info("Qdrant reconciliation verified: %s", result)
        return result

    async def _current_resume_token(self):
        if settings.qdrant_sync_mode != "change_stream":
            return None
        try:
            async with self._watch(None) as stream:
                await stream.try_next()
                return stream.resume_token
        except OperationFailure:
            logger.warning("Could not open a MongoDB change stream; set QDRANT_SYNC_MODE=poll", exc_info=True)
            return None

    async def _reconcile_held(
        self, force: bool = False, build: bool = False, allow_mass_delete: bool = False,
    ) -> Dict[str, Any]:
        """Full reconcile while holding a lease. Records the resume point captured before it started."""
        self._require_writer()
        start_token = await self._current_resume_token()
        try:
            result = await self._full_reconcile(force=force, build=build, allow_mass_delete=allow_mass_delete)
        except Exception as exc:
            self.last_result = {"failed": True, "error": type(exc).__name__}
            raise
        now = time.time()
        self.last_success_at = now
        self.last_full_reconcile_at = now
        self.last_result = result
        await self._claim_state(start_token)
        return result

    async def reconcile(self, force: bool = False, allow_mass_delete: bool = False) -> Dict[str, Any]:
        self._require_writer()
        async with self.lock:
            if not await self._acquire_lease():
                return {"skipped": True, "reason": "another_worker"}
            try:
                return await self._reconcile_held(force=force, allow_mass_delete=allow_mass_delete)
            except Exception:
                logger.exception("Qdrant reconciliation failed; alias not changed")
                raise
            finally:
                await self._release_lease()

    async def build(self, force: bool = False, allow_mass_delete: bool = False) -> Dict[str, Any]:
        """Backfill this schema version by its explicit name, then switch the alias to it."""
        self._require_writer()
        async with self.lock:
            key = f"{settings.qdrant_collection}:build:v{settings.qdrant_schema_version}"
            if not await self._acquire_lease(key):
                return {"skipped": True, "reason": "another_builder"}
            try:
                return await self._reconcile_held(force=force, build=True, allow_mass_delete=allow_mass_delete)
            finally:
                await self._release_lease()

    async def verify(self) -> Dict[str, int]:
        """Read-only single-pass comparison of MongoDB and the served index."""
        collection = self._served_collection()
        snapshot, orphans = await self._index_snapshot(collection)
        expected = missing = mismatched = 0
        seen: Set[str] = set()
        async for batch in self._active_batches():
            for tid, annotation in batch.items():
                expected += 1
                seen.add(tid)
                current = snapshot.get(tid)
                if current is None:
                    missing += 1
                elif current.get("content_hash") != self._payload(tid, annotation)["content_hash"]:
                    mismatched += 1
        count = await qdrant_store.call(lambda: qdrant_store.get_client().count(collection, exact=True))
        return {
            "expected": expected, "indexed": count.count, "missing": missing,
            "mismatched": mismatched, "extra": sum(tid not in seen for tid in snapshot) + len(orphans),
        }

    # ------------------------------------------------------------------ change stream

    def _change_pipeline(self):
        annotation, tweet = settings.mongo_annotation_collection, settings.mongo_tweet_collection
        overview = settings.mongo_overview_collection
        return [{"$match": {"$or": [
            {"ns.coll": annotation, "operationType": {"$in": ["insert", "update", "replace", "delete"]}},
            {"ns.coll": tweet, "operationType": {"$in": ["insert", "replace", "delete"]}},
            {"ns.coll": tweet, "operationType": "update", "$or": [
                {"updateDescription.updatedFields.is_deleted": {"$exists": True}},
                {"updateDescription.removedFields": "is_deleted"},
            ]},
            {"ns.coll": overview, "operationType": {"$in": ["insert", "update", "replace", "delete"]}},
        ]}}]

    def _watch(self, token):
        options: Dict[str, Any] = {"full_document": "updateLookup", "max_await_time_ms": 1000}
        if token is not None:
            options["resume_after"] = token
        return self._database().watch(self._change_pipeline(), **options)

    @staticmethod
    def _ids_from_change(change: Dict[str, Any]) -> Tuple[Set[str], Set[str]]:
        """Return (tweet IDs to sync, document IDs whose tweet must be looked up in Qdrant)."""
        collection = (change.get("ns") or {}).get("coll")
        document = change.get("fullDocument") or {}
        key = (change.get("documentKey") or {}).get("_id")
        if collection in (settings.mongo_annotation_collection, settings.mongo_overview_collection):
            if document.get("tweet_id"):
                return {str(document["tweet_id"])}, set()
            if key is not None:
                return set(), {str(key)}
        elif collection == settings.mongo_tweet_collection and document.get("id"):
            return {str(document["id"])}, set()
        # Hard-deleted tweets carry no `id`; the next full reconcile removes their points.
        return set(), set()

    async def _check_alias(self):
        await qdrant_store.refresh_ready()
        self._served_collection()

    async def _flush(self, tweet_ids: Set[str], document_ids: Set[str]):
        ids = set(tweet_ids) | await self._tweet_ids_for_documents(document_ids)
        result = await self.sync_tweet_ids(ids)
        self.events_synced += len(ids)
        self.last_event_sync_at = time.time()
        logger.info("Qdrant change sync tweets=%s result=%s", len(ids), result)

    async def _stream(self, token, full_due_at: float):
        pending: Set[str] = set()
        deleted_annotations: Set[str] = set()
        first_at: Optional[float] = None
        saved = token
        last_save = last_alias_check = time.monotonic()
        async with self._watch(token) as stream:
            while True:
                change = await stream.try_next()
                if change is not None:
                    tweet_ids, annotation_ids = self._ids_from_change(change)
                    pending |= tweet_ids
                    deleted_annotations |= annotation_ids
                    if first_at is None:
                        first_at = time.monotonic()
                now = time.monotonic()
                current = stream.resume_token
                size = len(pending) + len(deleted_annotations)
                if size and (change is None or size >= settings.qdrant_batch_size or now - first_at >= FLUSH_SECONDS):
                    if now - last_alias_check >= ALIAS_CHECK_SECONDS:
                        await self._check_alias()
                        last_alias_check = now
                    await self._flush(pending, deleted_annotations)
                    # The token advances only after Qdrant confirmed the writes.
                    await self._save_token(current)
                    saved, last_save = current, now
                    pending, deleted_annotations, first_at = set(), set(), None
                elif not size and current is not None and current != saved and now - last_save >= IDLE_TOKEN_SAVE_SECONDS:
                    await self._save_token(current)
                    saved, last_save = current, now
                await self._maybe_renew()
                if not size and time.time() >= full_due_at:
                    return

    async def _consume(self):
        await qdrant_store.refresh_ready()
        if qdrant_store.alias_version_mismatch:
            raise SchemaMismatch(
                f"Alias {settings.qdrant_collection} points to {qdrant_store.alias_target}; "
                f"this deployment embeds for {settings.qdrant_versioned_collection}"
            )
        state = await self._load_state()
        last_full = state.get("last_full_reconcile_at")
        interval = settings.qdrant_full_reconcile_interval_seconds
        if (
            state.get("resume_token") is None
            or not qdrant_store.ready
            or state.get("schema_version") not in (None, settings.qdrant_schema_version)
            or not isinstance(last_full, (int, float))
            or time.time() - last_full >= interval
        ):
            await self._reconcile_held()
            state = await self._load_state()
            last_full = self.last_full_reconcile_at
        self.last_full_reconcile_at = last_full
        self.paused_reason = None
        try:
            await self._stream(state.get("resume_token"), last_full + interval)
        except OperationFailure as exc:
            if exc.code not in RESUME_FAILURE_CODES:
                raise
            logger.warning("Change stream cannot resume (code=%s); running a full reconcile", exc.code)
            await self._state_collection().update_one(
                {"_id": settings.qdrant_collection}, {"$unset": {"resume_token": ""}},
            )

    async def _run(self):
        while True:
            try:
                if not self.initialized:
                    await self.initialize(self._database())
                if not settings.qdrant_sync_enabled:
                    self.role = "reader"
                    await qdrant_store.refresh_ready()
                    await asyncio.sleep(settings.qdrant_sync_interval_seconds)
                    continue
                if not await self._acquire_lease():
                    self.role = "standby"
                    await asyncio.sleep(LEASE_RENEW_SECONDS)
                    continue
                self.role = "writer"
                if settings.qdrant_sync_mode == "poll":
                    await self._reconcile_held()
                    await asyncio.sleep(settings.qdrant_sync_interval_seconds)
                else:
                    await self._consume()
            except asyncio.CancelledError:
                raise
            except (SchemaMismatch, MassDeletionRefused) as exc:
                self.paused_reason = str(exc)
                logger.warning("Qdrant sync paused: %s", exc)
                await asyncio.sleep(settings.qdrant_sync_interval_seconds)
            except Exception:
                logger.exception("Qdrant sync loop failed; will retry")
                await asyncio.sleep(settings.qdrant_sync_interval_seconds)

    def start(self):
        if self.task is None:
            self.task = asyncio.create_task(self._run(), name="qdrant-sync")

    async def close(self):
        if self.task is not None:
            self.task.cancel()
            try:
                await self.task
            except asyncio.CancelledError:
                pass
        self.task = None
        try:
            await self._release_lease()
        except Exception:
            logger.warning("Could not release Qdrant sync lease", exc_info=True)
        self.initialized = False
        await qdrant_store.close()

    def get_stats(self):
        return {
            "qdrant_search_enabled": qdrant_store.ready,
            "qdrant_alias": settings.qdrant_collection,
            "qdrant_collection": settings.qdrant_versioned_collection,
            "qdrant_alias_target": qdrant_store.alias_target,
            "qdrant_alias_version_mismatch": qdrant_store.alias_version_mismatch,
            "qdrant_sync_mode": settings.qdrant_sync_mode,
            "qdrant_sync_role": self.role,
            "qdrant_sync_paused_reason": self.paused_reason,
            "qdrant_last_success_at": self.last_success_at,
            "qdrant_last_full_reconcile_at": self.last_full_reconcile_at,
            "qdrant_last_event_sync_at": self.last_event_sync_at,
            "qdrant_events_synced": self.events_synced,
            "qdrant_last_result": self.last_result,
        }


qdrant_sync_service = QdrantSync()


async def get_qdrant_sync_service() -> QdrantSync:
    return qdrant_sync_service
