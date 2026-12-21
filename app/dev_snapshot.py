"""Refresh the isolated dev catalog from production (one-way: reaction -> reaction-dev).

    python -m app.dev_snapshot refresh --yes

Runs only with APP_ENV=dev. The source is read through SNAPSHOT_SOURCE_MONGODB_URI, which
should belong to a read-only Atlas user; the dev service never needs that credential.
Only the catalog collections (tweet, annotation) are copied. Contribution workflow
collections stay dev data. Qdrant is not written here: the dev sync worker picks the changes
up, or run `python -m app.qdrant_admin reconcile` to update the dev index immediately.
"""

import argparse
import asyncio
import json
import sys
from typing import Any, Dict, Optional

from motor.motor_asyncio import AsyncIOMotorClient

from app.cli_guard import print_banner
from app.config import Settings, settings

COPY_BATCH_SIZE = 1000
INDEX_OPTIONS = ("unique", "sparse", "partialFilterExpression", "expireAfterSeconds", "collation")


def snapshot_guard(config: Settings = settings) -> str:
    """Return the source database name, or raise if this process may not overwrite its target."""
    source_db = Settings.ENV_DATABASES["prod"]
    if config.app_env != "dev" or config.atlas_database != Settings.ENV_DATABASES["dev"]:
        raise SystemExit(
            f"dev_snapshot refuses to run for APP_ENV={config.app_env} / database={config.atlas_database}; "
            "it only overwrites the dev database"
        )
    if config.atlas_database == source_db:
        raise SystemExit("Source and target databases are identical")
    if not config.snapshot_source_mongodb_uri:
        raise SystemExit("SNAPSHOT_SOURCE_MONGODB_URI (read-only user on the prod database) is not set")
    return source_db


async def _copy_collection(source_db, target_db, name: str) -> Dict[str, Any]:
    temp = f"{name}__snapshot"
    await target_db.drop_collection(temp)
    copied = 0
    batch = []
    async for doc in source_db[name].find({}, batch_size=COPY_BATCH_SIZE):
        batch.append(doc)
        if len(batch) >= COPY_BATCH_SIZE:
            await target_db[temp].insert_many(batch, ordered=False)
            copied += len(batch)
            batch = []
    if batch:
        await target_db[temp].insert_many(batch, ordered=False)
        copied += len(batch)

    for index_name, spec in (await source_db[name].index_information()).items():
        if index_name == "_id_":
            continue
        options = {key: spec[key] for key in INDEX_OPTIONS if key in spec}
        await target_db[temp].create_index(spec["key"], name=index_name, **options)

    in_temp = await target_db[temp].count_documents({})
    if in_temp != copied:
        raise RuntimeError(f"{temp}: expected {copied} documents, found {in_temp}; target left unchanged")
    await target_db.client.admin.command(
        "renameCollection", f"{target_db.name}.{temp}", to=f"{target_db.name}.{name}", dropTarget=True,
    )
    return {"collection": name, "copied": copied, "verified": await target_db[name].count_documents({})}


async def refresh(source_client: Optional[AsyncIOMotorClient] = None,
                  target_client: Optional[AsyncIOMotorClient] = None):
    source_name = snapshot_guard()
    source_client = source_client or AsyncIOMotorClient(settings.snapshot_source_mongodb_uri)
    target_client = target_client or AsyncIOMotorClient(settings.mongodb_url)
    try:
        source_db = source_client[source_name]
        target_db = target_client[settings.atlas_database]
        results = []
        for name in (settings.mongo_tweet_collection, settings.mongo_annotation_collection):
            results.append(await _copy_collection(source_db, target_db, name))
        return {"source": source_name, "target": settings.atlas_database, "collections": results}
    finally:
        source_client.close()
        target_client.close()


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m app.dev_snapshot")
    commands = parser.add_subparsers(dest="command", required=True)
    refresh_parser = commands.add_parser("refresh", help="Replace dev tweet/annotation with a copy of prod")
    refresh_parser.add_argument("--yes", action="store_true", help="Confirm overwriting the dev catalog")
    args = parser.parse_args()
    print_banner()
    snapshot_guard()
    if not args.yes:
        print("Refusing to overwrite the dev catalog without --yes", file=sys.stderr)
        return 1
    print(json.dumps(asyncio.run(refresh()), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
