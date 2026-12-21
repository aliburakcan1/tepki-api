"""Read-only cutover report: dev-only contributions that never reached production.

    python -m app.env_report dev-only [--output dev_only.csv] [--dev-tweet-collection tweet-dev]

Lists approved contributions in the dev database whose tweet has no annotation in prod, or
whose approved title differs from prod. Nothing is copied or written to either database;
re-entering content goes through the prod UI.
"""

import argparse
import asyncio
import csv
import json
import sys
from typing import Any, Dict, List, Optional

from motor.motor_asyncio import AsyncIOMotorClient

from app.annotations.service import APPROVED, CONTRIBUTIONS
from app.cli_guard import print_banner
from app.config import Settings, settings

CSV_FIELDS = ["tweet_id", "author_uid", "reviewed_at", "title", "reason"]


async def dev_only(prod_db, dev_db, dev_tweet_collection: str) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    async for doc in dev_db[CONTRIBUTIONS].find(
        {"status": APPROVED}, {"tweet_id": 1, "author_uid": 1, "reviewed_at": 1, "fields.title": 1},
    ):
        title = (doc.get("fields") or {}).get("title")
        prod = await prod_db[settings.mongo_annotation_collection].find_one(
            {"tweet_id": doc["tweet_id"]}, {"title": 1},
        )
        if prod is None:
            reason = "missing_in_prod"
        elif (prod.get("title") or "") != (title or ""):
            reason = "content_differs"
        else:
            continue
        rows.append({
            "tweet_id": doc["tweet_id"], "author_uid": doc.get("author_uid"),
            "reviewed_at": doc.get("reviewed_at"), "title": title, "reason": reason,
        })

    prod_flags: Dict[str, bool] = {}
    async for doc in prod_db[settings.mongo_tweet_collection].find({}, {"_id": 0, "id": 1, "is_deleted": 1}):
        prod_flags[str(doc.get("id"))] = doc.get("is_deleted") is True
    differs = 0
    async for doc in dev_db[dev_tweet_collection].find({}, {"_id": 0, "id": 1, "is_deleted": 1}):
        tweet_id = str(doc.get("id"))
        if tweet_id in prod_flags and prod_flags[tweet_id] != (doc.get("is_deleted") is True):
            differs += 1
    return {"contributions": rows, "is_deleted_differs_informational": differs}


async def run(dev_tweet_collection: str, output: Optional[str]):
    if not settings.snapshot_source_mongodb_uri:
        raise SystemExit("SNAPSHOT_SOURCE_MONGODB_URI (read-only user on the prod database) is not set")
    prod_client = AsyncIOMotorClient(settings.snapshot_source_mongodb_uri)
    dev_client = AsyncIOMotorClient(settings.mongodb_url)
    try:
        result = await dev_only(
            prod_client[Settings.ENV_DATABASES["prod"]],
            dev_client[Settings.ENV_DATABASES["dev"]],
            dev_tweet_collection,
        )
    finally:
        prod_client.close()
        dev_client.close()
    if output:
        with open(output, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(result["contributions"])
    return {
        "dev_only_contributions": len(result["contributions"]),
        "is_deleted_differs_informational": result["is_deleted_differs_informational"],
        "csv": output,
    }


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m app.env_report")
    commands = parser.add_subparsers(dest="command", required=True)
    report = commands.add_parser("dev-only")
    report.add_argument("--output", default="dev_only_contributions.csv")
    report.add_argument(
        "--dev-tweet-collection", default=settings.mongo_tweet_collection,
        help="Dev tweet collection to compare (use tweet-dev for the pre-snapshot layout)",
    )
    args = parser.parse_args()
    print_banner()
    print(json.dumps(asyncio.run(run(args.dev_tweet_collection, args.output)), indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
