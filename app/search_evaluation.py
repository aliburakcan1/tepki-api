"""Read-only dev search evaluation; metadata labels are explicitly weak proxies."""
import argparse
import asyncio
import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.annotations.fields import FIELD_NAMES, normalize_fields

TweetId = Annotated[str, Field(pattern=r"^[0-9]{1,20}$")]
Grade = Annotated[int, Field(ge=0, le=3)]
Sort = Literal["relevance", "newest", "popular"]
SORTS: tuple[Sort, ...] = ("relevance", "newest", "popular")


class QueryCase(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    query: str = Field(min_length=1)
    category: str
    judgments: dict[TweetId, Grade]


class SimilarCase(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_id: TweetId
    judgments: dict[TweetId, Grade]


class Dataset(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: Literal[1] = 1
    label_kind: Literal["metadata_proxy", "human_judged"]
    provenance: str
    catalog_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    queries: list[QueryCase] = Field(min_length=1, max_length=100)
    similar: list[SimilarCase] = Field(min_length=1)


class Result(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["search", "similar"]
    case_id: str
    sort: Sort | None = None
    tweet_ids: list[TweetId]
    latency_ms: float = Field(ge=0, allow_inf_nan=False)
    search_backend: Literal["qdrant", "mongodb"]
    fallback_used: bool


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def spread(values: list[Any], count: int) -> list[Any]:
    return [values[i * len(values) // count] for i in range(count)] if len(values) > count else values


def build_dataset(catalog: list[dict[str, Any]]) -> Dataset:
    catalog = sorted(catalog, key=lambda item: item["tweet_id"])
    groups: dict[str, dict[str, dict[str, int]]] = {}
    display: dict[tuple[str, str], str] = {}
    for video in catalog:
        for field in ("title", "people", "program", "tags", "sport"):
            values = [video["title"]] if field == "title" else video[field]
            for value in values:
                key = value.casefold()
                groups.setdefault(field, {}).setdefault(key, {})[video["tweet_id"]] = 2
                display.setdefault((field, key), value)
    queries = []
    for field, values in groups.items():
        for key in spread(sorted(values), 14):
            queries.append(QueryCase(
                id=f"{field}-{len(queries) + 1}", query=display[(field, key)],
                category=field, judgments=values[key],
            ))
    for case in spread([case for case in queries if case.category == "tags"], 14):
        queries.append(QueryCase(
            id=f"natural-{len(queries) + 1}",
            query=f"{case.query} ile ilgili bir tepki videosu",
            category="natural_language", judgments=case.judgments,
        ))
    if not 50 <= len(queries) <= 100:
        raise ValueError("Dev catalog cannot supply 50-100 distinct proxy queries")

    labels = {
        video["tweet_id"]: {
            field: {value.casefold() for value in video[field]}
            for field in ("people", "program", "tags", "sport")
        } for video in catalog
    }
    sources = []
    for source, fields in labels.items():
        judgments = {}
        negatives = []
        for target, other in labels.items():
            if target == source:
                continue
            overlaps = [field for field in fields if fields[field] & other[field]]
            if overlaps:
                judgments[target] = 2 if any(field in overlaps for field in ("people", "program")) else 1
            else:
                negatives.append(target)
        if judgments and negatives:
            judgments.update({target: 0 for target in spread(negatives, 6)})
            sources.append(SimilarCase(source_id=source, judgments=judgments))
    if len(sources) < 30:
        raise ValueError("Dev catalog cannot supply 30 similar sources with positive and negative proxies")
    return Dataset(
        label_kind="metadata_proxy",
        provenance=(
            "Read-only active published dev annotations joined to active tweets; no private drafts, "
            "accounts or contributions. Exact title/label membership supplies search judgments. "
            "Similar positives share people/program (grade 2) or tags/sport (grade 1); six spread "
            "zero-overlap negatives are sampled. Natural-language prompts are metadata templates, "
            "not human relevance judgments. Owner review is required before ranking decisions."
        ),
        catalog_sha256=digest(catalog), queries=queries, similar=spread(sources, 30),
    )


def quality(ids: list[str], judgments: dict[str, int]) -> dict[str, float]:
    if len(ids) != len(set(ids)):
        raise ValueError("Evaluation results contain duplicate tweet IDs")
    positives = {tid for tid, grade in judgments.items() if grade > 0}
    if not positives:
        raise ValueError("Every evaluation case needs positive relevance judgments")
    dcg = sum((2 ** judgments.get(tid, 0) - 1) / math.log2(i + 2) for i, tid in enumerate(ids[:5]))
    ideal = sum((2 ** grade - 1) / math.log2(i + 2)
                for i, grade in enumerate(sorted(judgments.values(), reverse=True)[:5]))
    return {
        "recall_at_10": len(set(ids[:10]) & positives) / len(positives),
        "ndcg_at_5": dcg / ideal,
        "precision_at_6": len(set(ids[:6]) & positives) / 6,
        "judged_coverage_at_6": sum(tid in judgments for tid in ids[:6]) / len(ids[:6]) if ids[:6] else 0,
        "zero_result": float(not ids),
    }


def percentile(values: list[float], proportion: float) -> float:
    values = sorted(values)
    position = (len(values) - 1) * proportion
    low, high = math.floor(position), math.ceil(position)
    return values[low] + (values[high] - values[low]) * (position - low)


def summarize(dataset: Dataset, rows: list[Result]) -> dict[str, Any]:
    expected = {
        ("search", case.id, sort): case.judgments
        for case in dataset.queries for sort in SORTS
    } | {("similar", case.source_id, None): case.judgments for case in dataset.similar}
    if len(expected) != len(dataset.queries) * 3 + len(dataset.similar):
        raise ValueError("Dataset case identifiers must be unique")
    indexed = {(row.kind, row.case_id, row.sort): row for row in rows}
    if len(indexed) != len(rows) or indexed.keys() != expected.keys():
        raise ValueError("Results must contain exactly one row for every case and sort")
    metrics = {key: quality(row.tweet_ids, expected[key]) for key, row in indexed.items()}

    def group(kind: str, sort: Sort | None) -> dict[str, Any]:
        keys = [key for key in indexed if key[0] == kind and key[2] == sort]
        latency = [indexed[key].latency_ms for key in keys]
        names = ("precision_at_6", "judged_coverage_at_6") if kind == "similar" else (
            "recall_at_10", "ndcg_at_5", "zero_result",
        )
        return {
            "cases": len(keys),
            **{name: statistics.mean(metrics[key][name] for key in keys) for name in names},
            "latency_ms": {"p50": percentile(latency, .5), "p95": percentile(latency, .95)},
            "fallback_requests": sum(indexed[key].fallback_used for key in keys),
        }

    return {
        "schema_version": 1, "label_kind": dataset.label_kind,
        "provenance": dataset.provenance, "dataset_sha256": digest(dataset.model_dump()),
        "catalog_sha256": dataset.catalog_sha256,
        "unjudged_policy": "Unjudged IDs contribute zero gain; Precision@6 always divides by six.",
        "search": {sort: group("search", sort) for sort in SORTS},
        "similar": group("similar", None),
        "results": [row.model_dump() for row in rows],
    }


def require_dev() -> None:
    from app.config import settings
    if settings.app_env != "dev" or settings.atlas_database != "reaction-dev":
        raise ValueError("Search evaluation is restricted to APP_ENV=dev / reaction-dev")
    if settings.qdrant_sync_enabled or settings.tweet_deletion_checker_enabled:
        raise ValueError("Disable QDRANT_SYNC_ENABLED and TWEET_DELETION_CHECKER_ENABLED")


async def read_catalog(db: Any) -> list[dict[str, Any]]:
    from app.config import settings
    pipeline = [
        {"$match": {"is_deleted": {"$ne": True}, "tweet_id": {"$type": "string"}}},
        {"$sort": {"tweet_id": 1, "_id": 1}},
        {"$group": {"_id": "$tweet_id", "annotation": {"$first": "$$ROOT"}}},
        {"$replaceRoot": {"newRoot": "$annotation"}},
        {"$lookup": {
            "from": settings.mongo_tweet_collection, "localField": "tweet_id",
            "foreignField": "id", "as": "tweet",
            "pipeline": [{"$match": {"is_deleted": {"$ne": True}}},
                         {"$project": {"_id": 0, "views": 1, "timestamp": 1, "inserted_at": 1}},
                         {"$limit": 1}],
        }},
        {"$unwind": "$tweet"},
        {"$project": {"_id": 0, "tweet_id": 1, "description": 1, "tweet": 1,
                      **{field: 1 for field in FIELD_NAMES}}},
    ]
    documents = await db[settings.mongo_annotation_collection].aggregate(
        pipeline, maxTimeMS=60000
    ).to_list(length=None)
    catalog = []
    for doc in documents:
        fields = normalize_fields(doc)
        assert fields is not None
        catalog.append({"tweet_id": doc["tweet_id"], **fields, **doc["tweet"]})
    return sorted(catalog, key=lambda item: item["tweet_id"])


async def evaluate(repo: Any, dataset: Dataset, require_qdrant: bool) -> dict[str, Any]:
    import time
    rows = []
    for case in [*dataset.queries, *dataset.similar]:
        for sort in SORTS if isinstance(case, QueryCase) else (None,):
            started = time.perf_counter()
            if isinstance(case, QueryCase):
                response = await repo.search_videos(case.query, limit=10, sort=sort)
                kind, case_id = "search", case.id
            else:
                response = await repo.find_similar_videos(case.source_id, limit=6)
                kind, case_id = "similar", case.source_id
            if require_qdrant and response["search_backend"] != "qdrant":
                raise ValueError("Qdrant evaluation fell back; refuse a mislabeled hybrid baseline")
            rows.append(Result(
                kind=kind, case_id=case_id, sort=sort,
                tweet_ids=[video["tweet_id"] for video in response["videos"]],
                latency_ms=(time.perf_counter() - started) * 1000,
                search_backend=response["search_backend"], fallback_used=response["fallback_used"],
            ))
    return summarize(dataset, rows)


async def run(args: argparse.Namespace) -> dict[str, Any]:
    require_dev()
    from motor.motor_asyncio import AsyncIOMotorClient
    from app.config import settings
    from app.qdrant_store import qdrant_store
    from app.repository import VideoRepository

    client = AsyncIOMotorClient(settings.mongodb_url, serverSelectionTimeoutMS=15000)
    try:
        db = client[settings.atlas_database]
        catalog = await read_catalog(db)
        if args.command == "dataset":
            return build_dataset(catalog).model_dump()
        dataset = Dataset.model_validate_json(args.dataset.read_text(encoding="utf-8"))
        if dataset.catalog_sha256 != digest(catalog):
            raise ValueError("Dev catalog changed since labeling; refresh/review the dataset before evaluation")
        if args.backend == "qdrant":
            repo = VideoRepository()
            await qdrant_store.connect()
            await qdrant_store.refresh_ready()
            if not qdrant_store.ready:
                raise ValueError("Dev Qdrant alias is not ready; no initialization or writes will be attempted")
        else:
            class MongoEvaluationRepository(VideoRepository):
                async def _search(
                    self, query: str, page: int, limit: int,
                    exclude_tweet_id: str | None = None, session_id: str = "0",
                    sort: Sort | None = None,
                    filters: dict[str, list[str]] | None = None,
                ) -> dict[str, Any]:
                    queries = [query] if exclude_tweet_id else await self._alias_queries(query)
                    return await self._keyword_search(
                        query, page, limit, exclude_tweet_id, queries=queries, sort=sort, filters=filters,
                    )
            repo = MongoEvaluationRepository()
        repo._db = db
        report = await evaluate(repo, dataset, require_qdrant=args.backend == "qdrant")
        report["backend"] = args.backend
        report["qdrant_alias_target"] = qdrant_store.alias_target
        return report
    finally:
        await qdrant_store.close()
        client.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("dataset")
    build.add_argument("--output", type=Path, required=True)
    measure = commands.add_parser("evaluate")
    measure.add_argument("--dataset", type=Path, required=True)
    measure.add_argument("--backend", choices=("qdrant", "mongodb"), default="qdrant")
    measure.add_argument("--output", type=Path, required=True)
    replay = commands.add_parser("replay")
    replay.add_argument("--dataset", type=Path, required=True)
    replay.add_argument("--results", type=Path, required=True)
    replay.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "replay":
        dataset = Dataset.model_validate_json(args.dataset.read_text(encoding="utf-8"))
        captured = json.loads(args.results.read_text(encoding="utf-8"))
        report = summarize(dataset, [Result.model_validate(row) for row in captured["results"]])
    else:
        report = asyncio.run(run(args))
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.command == "dataset":
        print(f"metadata_proxy dataset: {len(report['queries'])} queries, {len(report['similar'])} similar sources")
    else:
        print(f"Labels: {report['label_kind']} (unjudged = zero gain)")
        for sort, metrics in report["search"].items():
            print(f"{sort}: Recall@10={metrics['recall_at_10']:.4f} nDCG@5={metrics['ndcg_at_5']:.4f} "
                  f"zero={metrics['zero_result']:.4f} p50/p95={metrics['latency_ms']}")
        print(f"Similar Precision@6={report['similar']['precision_at_6']:.4f}; "
              f"judged coverage={report['similar']['judged_coverage_at_6']:.4f}")


if __name__ == "__main__":
    main()
