"""Run from the service root: python -m app.qdrant_admin COMMAND.

Commands: smoke | reconcile | build | verify | status | migrate-prod | drop-legacy | filters-backfill.

Each APP_ENV owns its own alias (tepki-videos-<env>) and writes it from its own database.
Write commands against prod need --confirm-prod.

One-time split of the former shared index (APP_ENV=prod):
  migrate-prod  copies vectors from --source (default tepki-videos-dev-v1) into this env's
                versioned collection without re-embedding, reconciles it against the prod
                database and publishes the prod alias.
  drop-legacy   deletes --source and any alias pointing to it, only after the prod alias is
                served and holds at least as many points.
"""

import argparse
import asyncio
import json
import logging
from uuid import uuid4

from motor.motor_asyncio import AsyncIOMotorClient
from qdrant_client import models

from app.cli_guard import add_confirm_prod, print_banner, require_prod_confirmation
from app.config import settings
from app.qdrant_store import qdrant_store
from app.qdrant_sync import qdrant_sync_service
from app.search_text import DENSE_SIZE

logger = logging.getLogger(__name__)


async def smoke():
    await qdrant_store.connect()
    client = qdrant_store.get_client()
    name = f"tepki-smoke-{uuid4().hex}"
    created = False
    texts = [
        "Futbol ma\u00e7\u0131nda \u015fa\u015f\u0131ran spiker Arda Turan",
        "Kediyle oynarken kahkaha atan \u00e7ocuk",
        "\u0130stanbul'da ya\u011fmurlu havada m\u00fczik dinleyen insan",
    ]
    try:
        await client.create_collection(
            name,
            vectors_config={"dense": models.VectorParams(size=DENSE_SIZE, distance=models.Distance.COSINE)},
            sparse_vectors_config={"sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        created = True
        await client.upsert(name, points=[
            models.PointStruct(
                id=i,
                vector={
                    "dense": qdrant_store.dense_document(text),
                    "sparse": qdrant_store.sparse_document(text),
                },
                payload={"tweet_id": str(i), "is_deleted": False},
            ) for i, text in enumerate(texts, start=1)
        ], wait=True)
        queries = [
            ("Arda Turan", 1),
            ("kediyle oynarken", 2),
            ("\u0130stanbul ya\u011fmur", 3),
            ("futbol kar\u015f\u0131la\u015fmas\u0131n\u0131 anlatan yorumcu", 1),
        ]
        results = []
        for text, expected in queries:
            response = await client.query_points(
                name,
                prefetch=[
                    models.Prefetch(query=qdrant_store.dense_document(text, query=True), using="dense", limit=3),
                    models.Prefetch(query=qdrant_store.sparse_document(text), using="sparse", limit=3),
                ],
                query=models.RrfQuery(rrf=models.Rrf(k=60)), limit=3,
            )
            actual = response.points[0].id if response.points else None
            if actual != expected:
                raise RuntimeError(f"Synthetic hybrid smoke failed: expected={expected}, actual={actual}")
            results.append({"expected_id": expected, "actual_id": actual})
        return {"cloud_inference": "verified", "turkish_hybrid_checks": results}
    finally:
        if created:
            await client.delete_collection(name)
            logger.info("Deleted isolated synthetic smoke collection")
        await qdrant_store.close()


COPY_PAGE_SIZE = 256
LEGACY_SOURCE = "tepki-videos-dev-v1"


async def _count(client, name: str) -> int:
    return (await qdrant_store.call(lambda: client.count(name, exact=True))).count


async def copy_points(source: str, target: str) -> int:
    """Copy points with their stored vectors and payload; nothing is re-embedded."""
    client = qdrant_store.get_client()
    if source == target:
        raise SystemExit("Source and target collections must differ")
    if not await qdrant_store.call(lambda: client.collection_exists(source)):
        raise SystemExit(f"Source collection {source} does not exist")
    params = (await qdrant_store.call(lambda: client.get_collection(source))).config.params
    vectors, sparse = params.vectors, params.sparse_vectors or {}
    if (not isinstance(vectors, dict) or "dense" not in vectors or vectors["dense"].size != DENSE_SIZE
            or "sparse" not in sparse):
        raise SystemExit(f"Source collection {source} has an incompatible vector schema")
    copied, offset = 0, None
    while True:
        records, offset = await qdrant_store.call(lambda offset=offset: client.scroll(
            source, offset=offset, limit=COPY_PAGE_SIZE, with_payload=True, with_vectors=True,
        ))
        if records:
            points = [models.PointStruct(id=r.id, vector=r.vector, payload=r.payload or {}) for r in records]
            await qdrant_store.call(lambda points=points: client.upsert(target, points=points, wait=True))
            copied += len(points)
            if copied % (COPY_PAGE_SIZE * 40) == 0:
                logger.info("Qdrant copy progress copied=%s", copied)
        if offset is None:
            return copied


async def migrate_prod(source: str):
    client = qdrant_store.get_client()
    target = settings.qdrant_versioned_collection
    copied = await copy_points(source, target)
    logger.info("Copied %s points %s -> %s; reconciling against %s", copied, source, target,
                settings.atlas_database)
    # The copied points carry content hashes, so the build only re-embeds real differences.
    result = await qdrant_sync_service.build()
    return {"source": source, "source_points": await _count(client, source), "copied": copied, "build": result}


async def drop_legacy(source: str):
    client = qdrant_store.get_client()
    await qdrant_store.refresh_ready()
    served = settings.qdrant_versioned_collection
    if source == served:
        raise SystemExit(f"Refusing to drop {source}: it is this environment's served collection")
    if not qdrant_store.ready:
        raise SystemExit(f"Refusing to drop {source}: alias {settings.qdrant_collection} is not served yet")
    if not await qdrant_store.call(lambda: client.collection_exists(source)):
        return {"dropped": False, "reason": f"{source} does not exist"}
    legacy_points, served_points = await _count(client, source), await _count(client, served)
    if served_points < legacy_points:
        raise SystemExit(
            f"Refusing to drop {source} ({legacy_points} points): {served} has only {served_points}"
        )
    aliases = await qdrant_store.call(lambda: client.get_aliases())
    removed = [a.alias_name for a in aliases.aliases if a.collection_name == source]
    if removed:
        await qdrant_store.call(lambda: client.update_collection_aliases([
            models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=name)) for name in removed
        ]))
    await qdrant_store.call(lambda: client.delete_collection(source))
    return {"dropped": source, "points": legacy_points, "removed_aliases": removed, "served": served,
            "served_points": served_points}


async def execute(command: str, force: bool = False, source: str = LEGACY_SOURCE,
                  allow_mass_delete: bool = False, apply: bool = False):
    if command == "smoke":
        return await smoke()
    mongo = AsyncIOMotorClient(settings.mongodb_url, serverSelectionTimeoutMS=15000)
    try:
        await mongo.admin.command("ping")
        database = mongo[settings.atlas_database]
        if command == "filters-backfill":
            qdrant_sync_service.db = database
            await qdrant_store.connect()
            return await qdrant_sync_service.backfill_filters(apply=apply)
        if command == "status":
            await qdrant_store.connect()
            client = qdrant_store.get_client()
            aliases = await client.get_aliases()
            state = await database["_qdrant_sync_state"].find_one(
                {"_id": settings.qdrant_collection}, {"resume_token": 0},
            )
            return {
                **settings.describe(),
                "aliases": [alias.model_dump() for alias in aliases.aliases],
                "sync_state": state,
            }
        await qdrant_sync_service.initialize(database)
        if command == "migrate-prod":
            return await migrate_prod(source)
        if command == "drop-legacy":
            return await drop_legacy(source)
        if command == "verify":
            result = await qdrant_sync_service.verify()
            if (result["missing"] or result["mismatched"] or result["extra"]
                    or result["expected"] != result["indexed"]):
                raise RuntimeError(f"Qdrant verification failed: {result}")
            return result
        if command == "build":
            return await qdrant_sync_service.build(force=force, allow_mass_delete=allow_mass_delete)
        return await qdrant_sync_service.reconcile(force=force, allow_mass_delete=allow_mass_delete)
    finally:
        await qdrant_sync_service.close()
        mongo.close()


WRITE_COMMANDS = {"reconcile", "build", "migrate-prod", "drop-legacy"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=[
        "smoke", "reconcile", "build", "verify", "status", "migrate-prod", "drop-legacy", "filters-backfill",
    ])
    parser.add_argument("--force", action="store_true", help="Re-embed all active records")
    parser.add_argument("--apply", action="store_true",
                        help="Apply filters-backfill (default is read-only preview; never re-embeds)")
    parser.add_argument("--source", default=LEGACY_SOURCE,
                        help="Legacy collection for migrate-prod/drop-legacy (default: %(default)s)")
    parser.add_argument("--allow-mass-delete", action="store_true",
                        help="Let reconcile/build delete an index far larger than this database")
    add_confirm_prod(parser)
    args = parser.parse_args()
    if args.apply and args.command != "filters-backfill":
        parser.error("--apply is only valid for filters-backfill")
    if args.command == "filters-backfill" and args.force:
        parser.error("filters-backfill never re-embeds; --force is invalid")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    print_banner()
    if args.command in {"migrate-prod", "drop-legacy"} and settings.app_env != "prod":
        raise SystemExit(f"{args.command} runs only with APP_ENV=prod")
    if args.command in WRITE_COMMANDS or (args.command == "filters-backfill" and args.apply):
        if not settings.qdrant_sync_enabled:
            raise SystemExit(
                f"Refusing to {args.command}: QDRANT_SYNC_ENABLED=false for APP_ENV={settings.app_env}"
            )
        require_prod_confirmation(args.confirm_prod, f"run qdrant {args.command}")
    result = asyncio.run(execute(args.command, args.force, args.source, args.allow_mass_delete, args.apply))
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
