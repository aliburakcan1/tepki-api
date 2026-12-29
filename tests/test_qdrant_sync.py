import asyncio
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pymongo.errors import AutoReconnect, DuplicateKeyError, OperationFailure
from qdrant_client import models

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import settings
from app.qdrant_store import qdrant_store
from app.qdrant_sync import MassDeletionRefused, QdrantSync, SchemaMismatch
from app.search_text import content_hash, point_id

ALIAS = settings.qdrant_collection
VERSIONED = settings.qdrant_versioned_collection


@pytest.fixture
def writer(monkeypatch):
    """A writer deployment whose alias points at the collection it embeds for."""
    monkeypatch.setattr(settings, "qdrant_sync_enabled", True)
    monkeypatch.setattr(qdrant_store, "ready", True)
    monkeypatch.setattr(qdrant_store, "alias_target", VERSIONED)
    monkeypatch.setattr(qdrant_store, "refresh_ready", AsyncMock(return_value=True))
    sync = QdrantSync()
    monkeypatch.setattr(sync, "_maybe_renew", AsyncMock())
    return sync


def _source(*batches):
    async def active(ids=None):
        for batch in batches:
            yield {tid: value for tid, value in batch.items() if ids is None or tid in ids}
    return active


def _records(payloads):
    return [models.Record(id=point_id(tid), payload=payload) for tid, payload in payloads.items()]


def test_hash_sync_skips_unchanged_and_backfills_annotation_id_without_reembedding(monkeypatch, writer):
    async def run():
        original = {"title": "old"}
        stored = writer._payload("1", original)
        client = SimpleNamespace(
            retrieve=AsyncMock(return_value=_records({"1": stored})),
            upsert=AsyncMock(), batch_update_points=AsyncMock(),
        )
        monkeypatch.setattr(qdrant_store, "client", client)
        assert await writer._write_batch({"1": original}) == 0
        client.upsert.assert_not_called()
        client.batch_update_points.assert_not_called()
        assert client.retrieve.call_args.args[0] == ALIAS

        assert await writer._write_batch({"1": {"_id": "a1", "title": "old"}}) == 0
        client.upsert.assert_not_called()
        operation = client.batch_update_points.call_args.kwargs["update_operations"][0]
        assert operation.set_payload.payload == {"annotation_id": "a1"}

        client.upsert.side_effect = ValueError("unconfirmed batch")
        with pytest.raises(ValueError):
            await writer._write_batch({"1": {"title": "new"}})
        client.upsert.side_effect = None
        assert await writer._write_batch({"1": {"title": "new"}}) == 1
        assert client.upsert.call_args.args[0] == ALIAS
        point = client.upsert.call_args.kwargs["points"][0]
        assert point.id == point_id("1") and point.payload["tweet_id"] == "1"
        assert set(point.vector) == {"dense", "sparse"}
    asyncio.run(run())


def test_filter_backfill_is_explicit_payload_only_and_rejects_stale_vectors(monkeypatch, writer):
    from app.search_filters import filter_payload
    async def run():
        source = {"title": "Title", "people": ["Ada"], "program": "Show"}
        stored = {key: value for key, value in writer._payload("1", source).items() if not key.startswith("filter_")}
        monkeypatch.setattr(writer, "_active_batches", _source({"1": source}))
        acquire, release = AsyncMock(return_value=True), AsyncMock()
        monkeypatch.setattr(writer, "_acquire_lease", acquire)
        monkeypatch.setattr(writer, "_release_lease", release)
        monkeypatch.setattr(qdrant_store, "ensure_filter_indexes", AsyncMock())
        monkeypatch.setattr(qdrant_store, "filters_ready", AsyncMock(return_value=True))
        client = SimpleNamespace(
            retrieve=AsyncMock(return_value=_records({"1": stored})),
            count=AsyncMock(return_value=SimpleNamespace(count=1)),
            upsert=AsyncMock(), batch_update_points=AsyncMock(),
        )
        monkeypatch.setattr(qdrant_store, "client", client)
        assert (await writer.backfill_filters())["payload_updates"] == 1
        acquire.assert_not_awaited()
        client.batch_update_points.assert_not_awaited()
        result = await writer.backfill_filters(apply=True)
        assert result["applied"] and not result["missing"]
        client.upsert.assert_not_awaited()
        operation = client.batch_update_points.call_args.kwargs["update_operations"][0]
        assert operation.set_payload.payload == filter_payload(source)
        assert client.retrieve.call_args.kwargs["with_vectors"] is False
        release.assert_awaited_once()
        stored["content_hash"] = "stale"
        client.retrieve.return_value = _records({"1": stored})
        client.batch_update_points.reset_mock()
        with pytest.raises(RuntimeError, match="Reconcile"):
            await writer.backfill_filters(apply=True)
        client.batch_update_points.assert_not_awaited()
    asyncio.run(run())


def test_filter_field_moves_update_payload_without_reembedding_unchanged_text(monkeypatch, writer):
    async def run():
        old = {"title": "Title", "people": ["Ada"], "program": ["Show"]}
        new = {"title": "Title", "people": ["Ada", "Show"], "program": []}
        assert writer._payload("1", old)["content_hash"] == writer._payload("1", new)["content_hash"]
        client = SimpleNamespace(
            retrieve=AsyncMock(return_value=_records({"1": writer._payload("1", old)})),
            upsert=AsyncMock(), batch_update_points=AsyncMock(),
        )
        monkeypatch.setattr(qdrant_store, "client", client)
        assert await writer._write_batch({"1": new}) == 0
        client.upsert.assert_not_awaited()
        payload = client.batch_update_points.call_args.kwargs["update_operations"][0].set_payload.payload
        assert payload == {"filter_people": ["ada", "show"], "filter_program": []}
    asyncio.run(run())


def test_art_and_multiple_values_trigger_embedding_and_payload_update(monkeypatch, writer):
    async def run():
        old = {"title": "Title", "program": "Show"}
        client = SimpleNamespace(
            retrieve=AsyncMock(return_value=_records({"1": writer._payload("1", old)})),
            upsert=AsyncMock(), batch_update_points=AsyncMock(),
        )
        monkeypatch.setattr(qdrant_store, "client", client)
        assert await writer._write_batch({"1": {"title": "Title", "program": ["Show"]}}) == 0
        changed = {"title": "Title", "program": ["Show", "Second"], "art": ["Painting", "Dance"]}
        assert await writer._write_batch({"1": changed}) == 1
        point = client.upsert.call_args.kwargs["points"][0]
        assert point.payload["search_text"] == "Title Show Second Painting Dance"
        assert point.payload["content_hash"] != writer._payload("1", old)["content_hash"]
    asyncio.run(run())


def test_reader_environment_never_writes(monkeypatch):
    async def run():
        monkeypatch.setattr(settings, "qdrant_sync_enabled", False)
        client = SimpleNamespace(upsert=AsyncMock(), delete=AsyncMock())
        monkeypatch.setattr(qdrant_store, "client", client)
        sync = QdrantSync()
        for call in (sync.sync_tweet_ids(["1"]), sync.reconcile(), sync.build()):
            with pytest.raises(PermissionError):
                await call
        client.upsert.assert_not_called()
        client.delete.assert_not_called()
    asyncio.run(run())


def test_alias_mismatch_blocks_point_writes(monkeypatch, writer):
    async def run():
        monkeypatch.setattr(qdrant_store, "ready", False)
        monkeypatch.setattr(qdrant_store, "alias_target", "tepki-videos-dev-v99")
        client = SimpleNamespace(upsert=AsyncMock(), delete=AsyncMock(), retrieve=AsyncMock())
        monkeypatch.setattr(qdrant_store, "client", client)
        monkeypatch.setattr(writer, "_active_batches", _source({"1": {"title": "q"}}))
        with pytest.raises(SchemaMismatch):
            await writer.sync_tweet_ids(["1"])
        client.upsert.assert_not_called()
        client.delete.assert_not_called()
    asyncio.run(run())


def test_sync_tweet_ids_upserts_active_and_deletes_inactive_through_alias(monkeypatch, writer):
    async def run():
        client = SimpleNamespace(retrieve=AsyncMock(return_value=[]), upsert=AsyncMock(), delete=AsyncMock())
        monkeypatch.setattr(qdrant_store, "client", client)
        monkeypatch.setattr(writer, "_active_batches", _source({"1": {"title": "q"}}))
        assert await writer.sync_tweet_ids(["1", "2", "", None]) == {"upserted": 1, "removed": 1}
        assert client.upsert.call_args.args[0] == ALIAS
        assert client.delete.call_args.args[0] == ALIAS
        assert client.delete.call_args.kwargs["points_selector"].points == [point_id("2")]
    asyncio.run(run())


def test_incomplete_scan_never_deletes_or_publishes(monkeypatch, writer):
    async def run():
        async def broken_source(ids=None):
            yield {"1": {"title": "q"}}
            raise AutoReconnect("cursor interrupted")
        monkeypatch.setattr(qdrant_store, "alias_target", None)
        monkeypatch.setattr(writer, "_active_batches", broken_source)
        monkeypatch.setattr(writer, "_index_snapshot", AsyncMock(return_value=({"old": {}}, ["orphan"])))
        monkeypatch.setattr(writer, "_apply", AsyncMock())
        delete, publish, claim = AsyncMock(), AsyncMock(), AsyncMock()
        monkeypatch.setattr(writer, "_delete_points", delete)
        monkeypatch.setattr(writer, "_claim_state", claim)
        monkeypatch.setattr(writer, "_current_resume_token", AsyncMock(return_value={"_data": "t"}))
        monkeypatch.setattr(writer, "_acquire_lease", AsyncMock(return_value=True))
        monkeypatch.setattr(writer, "_release_lease", AsyncMock())
        monkeypatch.setattr(qdrant_store, "publish_alias", publish)
        with pytest.raises(AutoReconnect):
            await writer.reconcile()
        delete.assert_not_called()
        publish.assert_not_called()
        claim.assert_not_called()
    asyncio.run(run())


def test_full_reconcile_single_pass_rechecks_leftovers_and_verifies(monkeypatch, writer):
    async def run():
        unchanged = {"title": "same"}
        snapshot = {
            "same": writer._payload("same", unchanged),
            "late": {"content_hash": "old"},
            "gone": {"content_hash": "old"},
        }
        monkeypatch.setattr(writer, "_index_snapshot", AsyncMock(return_value=(snapshot, ["orphan"])))
        calls = []
        async def source(ids=None):
            calls.append(ids)
            if ids is None:
                yield {"same": unchanged, "new": {"title": "new"}}
            else:
                # "late" became active after the main cursor passed it.
                yield {tid: {"title": tid} for tid in ids if tid == "late"}
        monkeypatch.setattr(writer, "_active_batches", source)
        stored = {}
        async def retrieve(collection, ids, **kwargs):
            by_point = {point_id(t): t for t in stored}
            return [models.Record(id=i, payload=stored[by_point[str(i)]]) for i in ids if str(i) in by_point]
        async def upsert(collection, points, wait):
            assert collection == ALIAS
            stored.update({p.payload["tweet_id"]: p.payload for p in points})
        client = SimpleNamespace(
            retrieve=retrieve, upsert=upsert, delete=AsyncMock(), scroll=AsyncMock(),
            count=AsyncMock(return_value=SimpleNamespace(count=3)),
        )
        publish = AsyncMock()
        monkeypatch.setattr(qdrant_store, "client", client)
        monkeypatch.setattr(qdrant_store, "publish_alias", publish)
        result = await writer._full_reconcile()
        assert calls == [None, ["late", "gone"]]
        assert set(stored) == {"new", "late"}
        assert client.delete.call_args.kwargs["points_selector"].points == [point_id("gone"), "orphan"]
        assert result["expected"] == 3 and result["deleted"] == 2 and result["upserted"] == 2
        assert result["target"] == ALIAS and not result["published_alias"]
        publish.assert_not_called()

        client.count = AsyncMock(return_value=SimpleNamespace(count=4))
        with pytest.raises(RuntimeError, match="verification failed"):
            await writer._full_reconcile()
    asyncio.run(run())


def test_build_writes_versioned_collection_then_publishes(monkeypatch, writer):
    async def run():
        monkeypatch.setattr(writer, "_index_snapshot", AsyncMock(return_value=({}, [])))
        monkeypatch.setattr(writer, "_active_batches", _source({"1": {"title": "q"}}))
        apply = AsyncMock()
        monkeypatch.setattr(writer, "_apply", apply)
        monkeypatch.setattr(writer, "_retrieve", AsyncMock(return_value={"1": {
            "content_hash": writer._payload("1", {"title": "q"})["content_hash"]}}))
        client = SimpleNamespace(delete=AsyncMock(), count=AsyncMock(return_value=SimpleNamespace(count=1)))
        publish = AsyncMock()
        monkeypatch.setattr(qdrant_store, "client", client)
        monkeypatch.setattr(qdrant_store, "publish_alias", publish)
        result = await writer._full_reconcile(build=True)
        assert apply.call_args.args[0] == VERSIONED
        assert result["published_alias"]
        publish.assert_awaited_once()
    asyncio.run(run())


def test_reconcile_refuses_foreign_sized_index_before_any_write(monkeypatch, writer):
    async def run():
        snapshot = {str(i): {"content_hash": "x"} for i in range(5000)}
        monkeypatch.setattr(writer, "_index_snapshot", AsyncMock(return_value=(snapshot, [])))
        annotations = SimpleNamespace(count_documents=AsyncMock(return_value=1000))
        writer.db = {settings.mongo_annotation_collection: annotations}
        apply, delete = AsyncMock(), AsyncMock()
        monkeypatch.setattr(writer, "_apply", apply)
        monkeypatch.setattr(writer, "_delete_points", delete)
        monkeypatch.setattr(writer, "_active_batches", _source({"1": {"title": "q"}}))
        with pytest.raises(MassDeletionRefused):
            await writer._full_reconcile(build=True)
        apply.assert_not_called()
        delete.assert_not_called()

        # Comparable sizes, or an explicit override, proceed normally.
        annotations.count_documents = AsyncMock(return_value=4000)
        await writer._guard_foreign_index(VERSIONED, 5000, allow_mass_delete=False)
        annotations.count_documents = AsyncMock(return_value=1)
        await writer._guard_foreign_index(VERSIONED, 5000, allow_mass_delete=True)
        await writer._guard_foreign_index(VERSIONED, 999, allow_mass_delete=False)
    asyncio.run(run())


def test_copy_points_moves_stored_vectors_without_reembedding(monkeypatch):
    from app import qdrant_admin
    async def run():
        pages = {
            None: ([models.Record(id=1, payload={"tweet_id": "1"}, vector={"dense": [0.1]})], "next"),
            "next": ([models.Record(id=2, payload={"tweet_id": "2"}, vector={"dense": [0.2]})], None),
        }
        upserted = []
        async def upsert(collection, points, wait):
            upserted.append((collection, [(p.id, p.vector, p.payload) for p in points]))
        params = SimpleNamespace(
            vectors={"dense": SimpleNamespace(size=qdrant_admin.DENSE_SIZE)}, sparse_vectors={"sparse": object()},
        )
        client = SimpleNamespace(
            collection_exists=AsyncMock(return_value=True),
            get_collection=AsyncMock(return_value=SimpleNamespace(config=SimpleNamespace(params=params))),
            scroll=AsyncMock(side_effect=lambda name, offset, **kw: pages[offset]),
            upsert=upsert,
        )
        monkeypatch.setattr(qdrant_store, "client", client)
        assert await qdrant_admin.copy_points("legacy-v1", "target-v1") == 2
        assert upserted == [
            ("target-v1", [(1, {"dense": [0.1]}, {"tweet_id": "1"})]),
            ("target-v1", [(2, {"dense": [0.2]}, {"tweet_id": "2"})]),
        ]
        assert all(call.kwargs["with_vectors"] for call in client.scroll.call_args_list)
        with pytest.raises(SystemExit):
            await qdrant_admin.copy_points("same", "same")
    asyncio.run(run())


def test_change_events_map_to_tweet_ids():
    ann, tweet = settings.mongo_annotation_collection, settings.mongo_tweet_collection
    ids = QdrantSync._ids_from_change
    assert ids({"ns": {"coll": ann}, "fullDocument": {"tweet_id": 7}}) == ({"7"}, set())
    assert ids({"ns": {"coll": ann}, "documentKey": {"_id": "a1"}}) == (set(), {"a1"})
    assert ids({"ns": {"coll": tweet}, "fullDocument": {"id": "9"}}) == ({"9"}, set())
    assert ids({"ns": {"coll": tweet}, "documentKey": {"_id": "x"}}) == (set(), set())
    pipeline = QdrantSync()._change_pipeline()[0]["$match"]["$or"]
    tweet_update = pipeline[2]
    assert tweet_update["operationType"] == "update"
    assert "updateDescription.updatedFields.is_deleted" in str(tweet_update)


def test_deleted_annotation_resolves_tweet_through_annotation_id(monkeypatch, writer):
    async def run():
        client = SimpleNamespace(scroll=AsyncMock(return_value=(
            [models.Record(id=point_id("5"), payload={"tweet_id": "5"})], None)))
        monkeypatch.setattr(qdrant_store, "client", client)
        assert await writer._tweet_ids_for_documents({"a1"}) == {"5"}
        conditions = client.scroll.call_args.kwargs["scroll_filter"].should
        assert [(c.key, c.match.any) for c in conditions] == [("annotation_id", ["a1"]), ("overview_id", ["a1"])]
    asyncio.run(run())


def test_overview_text_is_embedded_after_annotation_text(writer):
    plain = {"title": "Title"}
    joined = {"title": "Title", "_overview": [{"_id": "o1", "transcript": "Merhaba  dünya", "summary": "Özet"}]}
    points, _ = writer._plan({"1": joined}, {"1": writer._payload("1", plain)})
    assert points[0].vector["dense"].text == "passage: Title Özet Merhaba dünya"
    assert points[0].vector["sparse"].text == "Title Özet Merhaba dünya"
    assert points[0].payload["overview_id"] == "o1"
    assert writer._plan({"1": joined}, {"1": writer._payload("1", joined)}) == ([], [])
    # Videos without an overview keep their hash, so the rollout does not re-embed them.
    assert writer._payload("1", plain)["content_hash"] == content_hash("Title", settings.qdrant_schema_version)


@pytest.mark.parametrize(("overview", "expected"), [
    ({"summary": "Özet", "transcript": ""}, "Title Özet"),
    ({"summary": "", "transcript": "Söz"}, "Title Söz"),
    ({"summary": None, "transcript": "Söz"}, "Title Söz"),
    ({"transcript": "Söz"}, "Title Söz"),
    ({"summary": "  \n ", "transcript": "-"}, "Title"),
    ({"summary": "", "transcript": ""}, "Title"),
    ({}, "Title"),
    ({"summary": " ", "transcript": "[Müzik] [telif hakkı nedeniyle atlandı]"}, "Title"),
    ({"summary": " ", "transcript": "..."}, "Title"),
    ({"transcript": "[Gülme] Gel buraya"}, "Title Gel buraya"),
])
def test_missing_or_blank_overview_fields_are_skipped(writer, overview, expected):
    source = {"title": "Title", "_overview": [{"_id": "o1", **overview}]}
    assert writer._payload("1", source)["search_text"] == expected
    # A blank overview must not cause a re-embed.
    points, _ = writer._plan({"1": source}, {"1": writer._payload("1", {"title": "Title"})})
    assert bool(points) == (expected != "Title")


def test_overview_source_and_events_are_wired():
    sync, overview = QdrantSync(), settings.mongo_overview_collection
    clause = sync._change_pipeline()[0]["$match"]["$or"][-1]
    assert clause["ns.coll"] == overview and "delete" in clause["operationType"]["$in"]
    lookups = [stage["$lookup"]["from"] for stage in sync._active_pipeline(["1"]) if "$lookup" in stage]
    assert lookups == [settings.mongo_tweet_collection, overview]
    ids = sync._ids_from_change
    assert ids({"ns": {"coll": overview}, "fullDocument": {"tweet_id": "7"}}) == ({"7"}, set())
    assert ids({"ns": {"coll": overview}, "documentKey": {"_id": "o1"}}) == (set(), {"o1"})


class FakeStream:
    def __init__(self, events):
        self.events = list(events)
        self.resume_token = None

    async def try_next(self):
        token, change = self.events.pop(0) if self.events else (self.resume_token, None)
        self.resume_token = token
        return change


def _patch_watch(monkeypatch, sync, stream):
    @asynccontextmanager
    async def watch(token):
        yield stream
    monkeypatch.setattr(sync, "_watch", watch)


def test_stream_advances_token_only_after_confirmed_flush(monkeypatch, writer):
    async def run():
        change = {"ns": {"coll": settings.mongo_annotation_collection}, "fullDocument": {"tweet_id": "1"}}
        save = AsyncMock()
        monkeypatch.setattr(writer, "_save_token", save)

        flush = AsyncMock(side_effect=RuntimeError("qdrant down"))
        monkeypatch.setattr(writer, "_flush", flush)
        _patch_watch(monkeypatch, writer, FakeStream([("t1", change), ("t2", None)]))
        with pytest.raises(RuntimeError):
            await writer._stream("t0", full_due_at=0)
        save.assert_not_called()

        flush = AsyncMock()
        monkeypatch.setattr(writer, "_flush", flush)
        _patch_watch(monkeypatch, writer, FakeStream([("t1", change), ("t2", None)]))
        await writer._stream("t0", full_due_at=0)
        flush.assert_awaited_once_with({"1"}, set())
        save.assert_awaited_once_with("t2")
    asyncio.run(run())


def _state(**fields):
    base = {"resume_token": "t0", "schema_version": settings.qdrant_schema_version,
            "last_full_reconcile_at": time.time()}
    return base | fields


def test_resume_failure_clears_token(monkeypatch, writer):
    async def run():
        state = SimpleNamespace(find_one=AsyncMock(return_value=_state()), update_one=AsyncMock())
        monkeypatch.setattr(writer, "_state_collection", lambda: state)
        reconcile = AsyncMock()
        monkeypatch.setattr(writer, "_reconcile_held", reconcile)
        monkeypatch.setattr(writer, "_stream", AsyncMock(side_effect=OperationFailure("lost", code=286)))
        await writer._consume()
        reconcile.assert_not_called()
        assert state.update_one.call_args.args[1] == {"$unset": {"resume_token": ""}}

        monkeypatch.setattr(writer, "_stream", AsyncMock(side_effect=OperationFailure("other", code=2)))
        with pytest.raises(OperationFailure):
            await writer._consume()
    asyncio.run(run())


def test_consume_reconciles_when_token_missing_or_schema_changed(monkeypatch, writer):
    async def run():
        for stored in (_state(resume_token=None), _state(schema_version=-1), _state(last_full_reconcile_at=0)):
            state = SimpleNamespace(find_one=AsyncMock(return_value=stored), update_one=AsyncMock())
            monkeypatch.setattr(writer, "_state_collection", lambda: state)
            reconcile = AsyncMock()
            stream = AsyncMock()
            monkeypatch.setattr(writer, "_reconcile_held", reconcile)
            monkeypatch.setattr(writer, "_stream", stream)
            writer.last_full_reconcile_at = time.time()
            await writer._consume()
            reconcile.assert_awaited_once()
            stream.assert_awaited_once()
    asyncio.run(run())


def test_alias_mismatch_pauses_without_writes_or_token_advance(monkeypatch, writer):
    async def run():
        monkeypatch.setattr(qdrant_store, "ready", False)
        monkeypatch.setattr(qdrant_store, "alias_target", "tepki-videos-dev-v99")
        reconcile, stream, save = AsyncMock(), AsyncMock(), AsyncMock()
        monkeypatch.setattr(writer, "_reconcile_held", reconcile)
        monkeypatch.setattr(writer, "_stream", stream)
        monkeypatch.setattr(writer, "_save_token", save)
        with pytest.raises(SchemaMismatch):
            await writer._consume()
        reconcile.assert_not_called()
        stream.assert_not_called()
        save.assert_not_called()
    asyncio.run(run())


def test_token_save_refuses_other_schema_and_lease_is_exclusive(monkeypatch, writer):
    async def run():
        state = SimpleNamespace(update_one=AsyncMock(side_effect=DuplicateKeyError("owned")))
        monkeypatch.setattr(writer, "_state_collection", lambda: state)
        with pytest.raises(SchemaMismatch):
            await writer._save_token("t1")
        lease = SimpleNamespace(find_one_and_update=AsyncMock(side_effect=DuplicateKeyError("owned")))
        monkeypatch.setattr(writer, "_lease_collection", lambda: lease)
        assert not await writer._acquire_lease()
    asyncio.run(run())
