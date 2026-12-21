"""Persistence and direct admin publication for annotation contributions.

Drafts stay private until an administrator publishes into the active
``annotation``/``tweet`` collections in one transaction. Legacy pending records
can still be reviewed or published directly.
"""
import logging
import re
import time
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

from bson import ObjectId
from bson.errors import InvalidId
from fastapi import HTTPException, status
from pymongo import DeleteOne, ReturnDocument
from pymongo.errors import DuplicateKeyError, PyMongoError
from pymongo.read_concern import ReadConcern
from pymongo.read_preferences import ReadPreference
from pymongo.write_concern import WriteConcern

from app.annotations.fields import FIELD_NAMES, VOCABULARY_FIELDS, normalize_fields, parse_tweet_input, valid_x_username
from app.annotations.resolver import XApiTweetResolver
from app.annotations.resolver import TweetResolutionError
from app.annotations.public_metadata import PublicTweetResolver
from app.qdrant_store import SearchUnavailable
from app.search import search_service

logger = logging.getLogger(__name__)

CONTRIBUTIONS = "annotation_contribution"
CANDIDATES = "annotation_tweet_candidate"
PUBLICATIONS = "annotation_publication"
TRENDING = "video_trending"
SOURCE_ANNOTATIONS = "annotation"
SOURCE_TWEETS = "tweet"
CANDIDATE_TTL_SECONDS = 7 * 24 * 3600
VOCABULARY_LIMIT = 20
VOCABULARY_CACHE_SECONDS = 300
VOCABULARY_CACHE_MAX = 500
TRANSACTION_ATTEMPTS = 3
SUGGESTION_DEPTH = 30
SUGGESTION_MIN_TEXT = 3
SUGGESTION_LIMITS = {"tags": 10, "people": 6, "program": 3, "music": 3, "animal": 3, "sport": 3, "art": 3}

DRAFT, PENDING, APPROVED, REJECTED = "draft", "pending", "approved", "rejected"


def utcnow() -> datetime:
    # Naive UTC truncated to BSON millisecond precision.
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    return now.replace(microsecond=now.microsecond // 1000 * 1000)


def _iso(value: Optional[datetime]) -> Optional[str]:
    if value is None:
        return None
    if value.tzinfo is not None:
        value = value.astimezone(timezone.utc).replace(tzinfo=None)
    return value.isoformat(timespec="milliseconds") + "Z"


def _error(code: int, detail: str) -> HTTPException:
    return HTTPException(status_code=code, detail=detail)


def serialize_contribution(doc: Dict[str, Any]) -> Dict[str, Any]:
    result = {
        "id": str(doc["_id"]),
        "tweet_id": doc["tweet_id"],
        "fields": normalize_fields(doc.get("fields") or {}),
        "status": doc["status"],
        "revision": int(doc["revision"]),
        "created_at": _iso(doc["created_at"]),
        "updated_at": _iso(doc["updated_at"]),
        "author_uid": doc["author_uid"],
        "base_fields": normalize_fields(doc["base_fields"]) if doc.get("base_fields") is not None else None,
    }
    for key in ("submitted_at", "reviewed_at"):
        if doc.get(key) is not None:
            result[key] = _iso(doc[key])
    if doc.get("reason"):
        result["reason"] = doc["reason"]
    return result


def _object_id(contribution_id: str) -> ObjectId:
    try:
        return ObjectId(contribution_id)
    except (InvalidId, TypeError):
        raise _error(status.HTTP_404_NOT_FOUND, "Contribution not found")


class AnnotationContributionService:
    def __init__(
        self,
        client: Any,
        database_name: str,
        resolver: XApiTweetResolver,
        page_size: int = 20,
        annotation_collection: str = SOURCE_ANNOTATIONS,
        tweet_collection: str = SOURCE_TWEETS,
    ):
        self.client = client
        db = client[database_name]
        self.database_name = database_name
        self.contributions = db[CONTRIBUTIONS]
        self.candidates = db[CANDIDATES]
        self.publications = db[PUBLICATIONS]
        self.trending = db[TRENDING]
        self.annotations = db[annotation_collection]
        self.tweets = db[tweet_collection]
        self.resolver = resolver
        self.page_size = page_size
        self.search = search_service
        self._vocabulary_cache: Dict[Tuple[str, str], Tuple[float, List[str]]] = {}

    async def ensure_indexes(self) -> None:
        await self.annotations.create_index("updated_at", name="annotation_updated_at")
        await self.annotations.create_index("created_at", name="annotation_created_at")
        await self.trending.create_index([("marked_at", -1), ("_id", -1)], name="trending_marked_at")
        await self.contributions.create_index(
            [("author_uid", 1), ("tweet_id", 1)], unique=True, name="author_tweet_unique",
        )
        await self.contributions.create_index(
            [("status", 1), ("submitted_at", 1), ("_id", 1)], name="review_queue",
        )
        await self.contributions.create_index(
            [("author_uid", 1), ("updated_at", -1), ("_id", -1)], name="author_recent",
        )
        await self.candidates.create_index(
            "resolved_at", expireAfterSeconds=CANDIDATE_TTL_SECONDS, name="candidate_ttl",
        )
        logger.info("Annotation contribution indexes ensured in %s", self.database_name)

    # Source catalog reads -------------------------------------------------

    async def _published_document(self, tweet_id: str, session=None) -> Optional[Dict[str, Any]]:
        # Earliest _id is canonical when legacy duplicates exist (same rule as search hydration).
        return await self.annotations.find_one({"tweet_id": tweet_id}, sort=[("_id", 1)], session=session)

    async def _tweet_known(self, tweet_id: str, session=None) -> bool:
        return await self.tweets.find_one({"id": tweet_id}, {"_id": 1}, session=session) is not None

    async def _candidate(self, tweet_id: str) -> Optional[Dict[str, Any]]:
        return await self.candidates.find_one({"_id": tweet_id})

    # Resolution -----------------------------------------------------------

    async def resolve(self, uid: str, raw_input: str) -> str:
        try:
            tweet_id = parse_tweet_input(raw_input)
        except ValueError as exc:
            raise _error(status.HTTP_400_BAD_REQUEST, f"Invalid tweet reference: {exc}")
        if await self._tweet_known(tweet_id) or await self._candidate(tweet_id):
            return tweet_id
        metadata = {"id": tweet_id, "embed_only": True}
        await self.candidates.update_one(
            {"_id": tweet_id},
            {"$set": {"tweet": metadata, "resolved_at": utcnow(), "resolved_by": uid}},
            upsert=True,
        )
        logger.info("Prepared embed-only tweet uid=%s tweet_id=%s", uid, tweet_id)
        return tweet_id

    # Editor and drafts ----------------------------------------------------

    async def editor(self, uid: str, tweet_id: str) -> Dict[str, Any]:
        contribution = await self.contributions.find_one({"author_uid": uid, "tweet_id": tweet_id})
        published = normalize_fields(await self._published_document(tweet_id))
        if contribution is None and published is None:
            if not await self._tweet_known(tweet_id) and not await self._candidate(tweet_id):
                raise _error(status.HTTP_404_NOT_FOUND,
                             "Tweet is not in the catalog; resolve it first with POST /api/annotations/resolve")
        trending = await self.trending.find_one({"_id": tweet_id}, {"_id": 1})
        return {
            "tweet_id": tweet_id,
            "published": published,
            "contribution": serialize_contribution(contribution) if contribution else None,
            "is_trending": trending is not None,
        }

    async def set_trending(self, uid: str, tweet_id: str, trending: bool) -> bool:
        if trending:
            if not await self._published_document(tweet_id) and not await self._tweet_known(tweet_id) and not await self._candidate(tweet_id):
                raise _error(status.HTTP_404_NOT_FOUND, "Tweet is not in the catalog; resolve it first")
            await self.trending.update_one(
                {"_id": tweet_id},
                {"$setOnInsert": {"tweet_id": tweet_id, "marked_at": utcnow(), "editor_uid": uid}},
                upsert=True,
            )
        else:
            await self.trending.delete_one({"_id": tweet_id})
        return trending

    async def save_draft(
        self, uid: str, tweet_id: str, fields: Dict[str, Any], revision: Optional[int],
        *, rebase: bool = False,
    ) -> Dict[str, Any]:
        now = utcnow()
        published = normalize_fields(await self._published_document(tweet_id))
        if rebase:
            if revision is None:
                raise _error(422, "A revision is required to reload a draft")
            fields = published if published is not None else normalize_fields({})
        if revision is None:
            existing = await self.contributions.find_one({"author_uid": uid, "tweet_id": tweet_id}, {"revision": 1})
            if existing is not None:
                raise _error(status.HTTP_409_CONFLICT,
                             f"You already have a contribution for this tweet (revision {existing['revision']}); reload it")
            metadata = None
            if not await self._tweet_known(tweet_id):
                candidate = await self._candidate(tweet_id)
                if candidate is None and published is None:
                    raise _error(status.HTTP_404_NOT_FOUND,
                                 "Tweet is not in the catalog; resolve it first with POST /api/annotations/resolve")
                metadata = candidate["tweet"] if candidate else {"id": tweet_id, "embed_only": True}
            doc = {
                "_id": ObjectId(), "tweet_id": tweet_id, "author_uid": uid, "fields": fields,
                "base_fields": published, "status": DRAFT, "revision": 1,
                "created_at": now, "updated_at": now, "tweet_metadata": metadata,
            }
            try:
                await self.contributions.insert_one(doc)
            except DuplicateKeyError:
                raise _error(status.HTTP_409_CONFLICT, "You already have a contribution for this tweet; reload it")
            logger.info("Draft created uid=%s tweet_id=%s id=%s", uid, tweet_id, doc["_id"])
            return serialize_contribution(doc)

        existing = await self.contributions.find_one({"author_uid": uid, "tweet_id": tweet_id})
        if existing is None:
            raise _error(status.HTTP_404_NOT_FOUND, "No contribution exists for this tweet; save with revision null to create one")
        if existing["revision"] != revision:
            raise _error(status.HTTP_409_CONFLICT,
                         f"Contribution was modified elsewhere (current revision {existing['revision']}); reload it")
        update: Dict[str, Any] = {
            "$set": {"fields": fields, "status": DRAFT, "updated_at": now},
            "$inc": {"revision": 1},
        }
        if rebase or existing["status"] in (APPROVED, REJECTED):
            # Start a new revision on top of the latest publication.
            update["$set"]["base_fields"] = published
            update["$unset"] = {"submitted_at": "", "reviewed_at": "", "reviewer_uid": "", "reason": ""}
        updated = await self.contributions.find_one_and_update(
            {"_id": existing["_id"], "revision": revision, "status": existing["status"]},
            update, return_document=ReturnDocument.AFTER,
        )
        if updated is None:
            raise _error(status.HTTP_409_CONFLICT, "Contribution was modified concurrently; reload it")
        return serialize_contribution(updated)

    async def submit(self, uid: str, contribution_id: str, revision: int) -> Dict[str, Any]:
        """Publish the administrator's own draft without a separate review step."""
        oid = _object_id(contribution_id)
        draft = await self.contributions.find_one({"_id": oid, "author_uid": uid})
        if draft is None:
            raise _error(404, "Contribution not found")
        if draft["status"] == APPROVED and draft["revision"] == revision + 1 and draft.get("reviewer_uid") == uid:
            return serialize_contribution(draft)
        if draft["revision"] != revision or draft["status"] not in (DRAFT, REJECTED, PENDING):
            raise _error(409, "Contribution changed; reload the current record")
        if not normalize_fields(draft["fields"])["title"]:
            raise _error(422, "Title is required for publication")
        tweet = await self.tweets.find_one({"id": draft["tweet_id"]})
        metadata = draft.get("tweet_metadata")
        existing_metadata = tweet or metadata or {}
        complete = (
            existing_metadata.get("embed_only") is not True
            and bool(existing_metadata.get("download_link"))
            and existing_metadata.get("media_duration") is not None
            and bool(existing_metadata.get("timestamp"))
        )
        if not complete:
            try:
                metadata = await PublicTweetResolver(self.resolver.timeout_seconds).resolve(draft["tweet_id"])
            except TweetResolutionError as exc:
                raise _error(exc.status_code, exc.detail) from exc
        doc = await self._run_transaction(
            lambda session: self._approve_in_transaction(
                session, uid, oid, revision, None, None, direct=True, resolved_metadata=metadata,
            ),
        )
        self._vocabulary_cache.clear()
        logger.info("Annotation published directly admin=%s id=%s tweet_id=%s", uid, oid, doc["tweet_id"])
        return serialize_contribution(doc)

    # Listings -------------------------------------------------------------

    async def _page(self, query: Dict[str, Any], sort: List[Tuple[str, int]], page: int) -> Dict[str, Any]:
        skip = (page - 1) * self.page_size
        docs = await self.contributions.find(query).sort(sort).skip(skip).limit(self.page_size + 1).to_list(
            length=self.page_size + 1)
        return {
            "items": [serialize_contribution(doc) for doc in docs[:self.page_size]],
            "has_more": len(docs) > self.page_size,
        }

    async def list_mine(self, uid: str, page: int) -> Dict[str, Any]:
        return await self._page({"author_uid": uid}, [("updated_at", -1), ("_id", -1)], page)

    async def list_catalog(self, page: int, query: str = "") -> Dict[str, Any]:
        """Browse published annotations, including records predating contributions."""
        query = query.strip()
        match: Dict[str, Any] = {}
        if query:
            match = {"$or": [
                {"tweet_id": query},
                {"title": {"$regex": re.escape(query), "$options": "i"}},
            ]}
        page_size = 20
        total = await self.annotations.count_documents(match)
        docs = await self.annotations.find(match).sort([("_id", -1)]).skip(
            (page - 1) * page_size,
        ).limit(page_size).to_list(length=page_size)
        tweet_ids = [doc["tweet_id"] for doc in docs]
        tweets = {
            doc["id"]: doc
            for doc in await self.tweets.find({"id": {"$in": tweet_ids}}).to_list(length=page_size)
        }
        items = []
        for doc in docs:
            tweet_id = doc["tweet_id"]
            tweet = tweets.get(tweet_id)
            items.append({
                "id": str(doc["_id"]),
                "tweet_id": tweet_id,
                "fields": normalize_fields(doc),
                "tweet_state": ("missing" if tweet is None else
                                "deleted" if tweet.get("is_deleted") is True else "active"),
                "updated_at": _iso(doc["updated_at"]) if isinstance(doc.get("updated_at"), datetime) else None,
                "inserted_at": tweet.get("inserted_at") if tweet is not None else None,
            })
        return {
            "items": items, "total": total, "page": page, "page_size": page_size,
            "total_pages": (total + page_size - 1) // page_size,
            "has_more": page * page_size < total,
        }

    async def list_review(self, page: int) -> Dict[str, Any]:
        return await self._page({"status": PENDING}, [("submitted_at", 1), ("_id", 1)], page)

    async def get_for_review(self, contribution_id: str) -> Dict[str, Any]:
        doc = await self.contributions.find_one({"_id": _object_id(contribution_id)})
        if doc is None:
            raise _error(status.HTTP_404_NOT_FOUND, "Contribution not found")
        return serialize_contribution(doc)

    # Moderation -----------------------------------------------------------

    async def review(
        self, admin_uid: str, contribution_id: str, decision: str, revision: int,
        reason: Optional[str], fields: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        oid = _object_id(contribution_id)
        reason = (reason or "").strip() or None
        if decision == "reject":
            if not reason:
                raise _error(status.HTTP_422_UNPROCESSABLE_ENTITY, "A reason is required for rejection")
            return await self._reject(admin_uid, oid, revision, reason)
        if fields is not None and not fields["title"]:
            raise _error(422, "Title is required for approval")
        doc = await self._run_transaction(
            lambda session: self._approve_in_transaction(session, admin_uid, oid, revision, reason, fields),
        )
        logger.info("Contribution approved and published admin=%s id=%s tweet_id=%s", admin_uid, oid, doc["tweet_id"])
        return serialize_contribution(doc)

    async def _reject(self, admin_uid: str, oid: ObjectId, revision: int, reason: Optional[str]) -> Dict[str, Any]:
        now = utcnow()
        update: Dict[str, Any] = {
            "$set": {"status": REJECTED, "reviewed_at": now, "updated_at": now, "reviewer_uid": admin_uid},
            "$inc": {"revision": 1},
        }
        if reason:
            update["$set"]["reason"] = reason
        else:
            update["$unset"] = {"reason": ""}
        updated = await self.contributions.find_one_and_update(
            {"_id": oid, "status": PENDING, "revision": revision}, update, return_document=ReturnDocument.AFTER,
        )
        if updated is None:
            await self._raise_review_state(oid, revision)
        logger.info("Contribution rejected admin=%s id=%s", admin_uid, oid)
        return serialize_contribution(updated)

    async def _raise_review_state(self, oid: ObjectId, revision: int, session=None) -> None:
        doc = await self.contributions.find_one({"_id": oid}, session=session)
        if doc is None:
            raise _error(status.HTTP_404_NOT_FOUND, "Contribution not found")
        if doc["status"] != PENDING:
            raise _error(status.HTTP_409_CONFLICT, f"Contribution is not pending review (status is {doc['status']})")
        raise _error(status.HTTP_409_CONFLICT,
                     f"Contribution was modified elsewhere (current revision {doc['revision']}); reload it")

    async def _run_transaction(self, operation: Callable[[Any], Awaitable[Dict[str, Any]]]) -> Dict[str, Any]:
        async with await self.client.start_session() as session:
            for attempt in range(1, TRANSACTION_ATTEMPTS + 1):
                try:
                    async with session.start_transaction(
                        read_concern=ReadConcern("snapshot"),
                        write_concern=WriteConcern("majority"),
                        read_preference=ReadPreference.PRIMARY,
                    ):
                        return await operation(session)
                except PyMongoError as exc:
                    retryable = (exc.has_error_label("TransientTransactionError")
                                 or exc.has_error_label("UnknownTransactionCommitResult"))
                    if retryable and attempt < TRANSACTION_ATTEMPTS:
                        logger.warning("Publication transaction retry attempt=%s error=%s", attempt, type(exc).__name__)
                        continue
                    if isinstance(exc, DuplicateKeyError):
                        logger.error("Publication duplicate key: %s", exc)
                        raise _error(status.HTTP_409_CONFLICT,
                                     "Tweet was published concurrently; reload the current record")
                    raise
        raise RuntimeError("unreachable")

    async def _approve_in_transaction(
        self, session, admin_uid: str, oid: ObjectId, revision: int,
        reason: Optional[str], override_fields: Optional[Dict[str, Any]],
        *, direct: bool = False,
        resolved_metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        doc = await self.contributions.find_one({"_id": oid}, session=session)
        if doc is None or (direct and doc["author_uid"] != admin_uid):
            raise _error(status.HTTP_404_NOT_FOUND, "Contribution not found")
        if (doc["status"] == APPROVED and doc["revision"] == revision + 1
                and doc.get("reviewer_uid") == admin_uid):
            # Retried request whose commit already succeeded.
            return doc
        allowed_statuses = (DRAFT, REJECTED, PENDING) if direct else (PENDING,)
        if doc["status"] not in allowed_statuses:
            detail = (f"Contribution cannot be published (status is {doc['status']})" if direct
                      else f"Contribution is not pending review (status is {doc['status']})")
            raise _error(status.HTTP_409_CONFLICT, detail)
        if doc["revision"] != revision:
            raise _error(status.HTTP_409_CONFLICT,
                         f"Contribution was modified elsewhere (current revision {doc['revision']}); reload it")
        tweet_id = doc["tweet_id"]
        final_fields = override_fields if override_fields is not None else normalize_fields(doc["fields"])
        if not final_fields["title"]:
            raise _error(422, "Title is required for publication")
        if direct and doc.get("base_fields") is not None and normalize_fields(doc["base_fields"]) == final_fields:
            raise _error(422, "No changes compared to the published annotation")

        now = utcnow()
        # Serializes concurrent publications of the same tweet (write conflict -> retry).
        await self.publications.find_one_and_update(
            {"_id": tweet_id},
            {"$inc": {"version": 1}, "$set": {"updated_at": now, "last_contribution_id": oid}},
            upsert=True, session=session,
        )
        current = await self._published_document(tweet_id, session=session)
        base = normalize_fields(doc["base_fields"]) if doc.get("base_fields") is not None else None
        if normalize_fields(current) != base:
            logger.warning("Publication blocked by published base conflict id=%s tweet_id=%s", oid, tweet_id)
            raise _error(status.HTTP_409_CONFLICT,
                         "The published annotation changed after this contribution was started; "
                         + ("reload the current record before publishing"
                            if direct else "reject it so the author can revise from the latest version"))

        tweet_document = None
        if not await self._tweet_known(tweet_id, session=session):
            metadata = resolved_metadata or doc.get("tweet_metadata")
            if not metadata:
                candidate = await self.candidates.find_one({"_id": tweet_id}, session=session)
                metadata = candidate.get("tweet") if candidate else None
            if not metadata:
                raise _error(status.HTTP_409_CONFLICT,
                             "Tweet metadata is missing for this new tweet; the author must resolve it again")
            tweet_document = {
                "id": tweet_id,
                "timestamp": int(metadata.get("timestamp") or 0),
                "download_link": metadata.get("download_link") or "",
                "views": metadata.get("views"),
                "sensitive": bool(metadata.get("sensitive")),
                "media_duration": metadata.get("media_duration") or 0,
                "inserted_at": int(time.time()),
                "source": "annotation_contribution",
                "is_deleted": False,
            }
            username = valid_x_username(metadata.get("author_username"))
            if username:
                tweet_document["author_username"] = username
            if metadata.get("embed_only") is True:
                tweet_document.update(
                    embed_only=True, timestamp=None, download_link=None,
                    views=None, sensitive=None, media_duration=None,
                )

        published_values = {name: final_fields[name] for name in FIELD_NAMES}
        # Publish the annotation before its new tweet within the same transaction.
        if current is None:
            await self.annotations.insert_one(
                {"tweet_id": tweet_id, **published_values, "updated_at": now, "last_contribution_id": oid},
                session=session,
            )
        else:
            await self.annotations.update_one(
                {"_id": current["_id"]},
                {"$set": {**published_values, "updated_at": now, "last_contribution_id": oid}},
                session=session,
            )
        if tweet_document is not None:
            await self.tweets.insert_one(tweet_document, session=session)
        elif resolved_metadata is not None and direct:
            existing_tweet = await self.tweets.find_one({"id": tweet_id}, session=session)
            if existing_tweet and (existing_tweet.get("embed_only") is True
                                   or not existing_tweet.get("download_link")
                                   or existing_tweet.get("media_duration") is None
                                   or not existing_tweet.get("timestamp")):
                updates = {key: resolved_metadata[key] for key in
                           ("download_link", "media_duration", "timestamp", "views", "sensitive")}
                username = valid_x_username(resolved_metadata.get("author_username"))
                if username:
                    updates["author_username"] = username
                await self.tweets.update_one(
                    {"_id": existing_tweet["_id"]},
                    {"$set": updates,
                     "$unset": {"embed_only": ""}},
                    session=session,
                )

        review_set: Dict[str, Any] = {
            "status": APPROVED, "fields": final_fields, "reviewed_at": now, "updated_at": now,
            "reviewer_uid": admin_uid,
        }
        if direct:
            review_set["submitted_at"] = now
            review_set["publication_mode"] = "direct"
        update: Dict[str, Any] = {"$set": review_set, "$inc": {"revision": 1}}
        if reason:
            review_set["reason"] = reason
        else:
            update["$unset"] = {"reason": ""}
        updated = await self.contributions.find_one_and_update(
            {"_id": oid, "status": doc["status"], "revision": revision}, update,
            return_document=ReturnDocument.AFTER, session=session,
        )
        if updated is None:
            await self._raise_review_state(oid, revision, session=session)
        return updated

    # Vocabulary -----------------------------------------------------------

    async def vocabulary(self, field: str, query: str) -> List[str]:
        if field not in VOCABULARY_FIELDS:
            raise _error(422, "Unsupported vocabulary field")
        query = " ".join(query.split())
        key = (field, query.casefold())
        cached = self._vocabulary_cache.get(key)
        if cached and time.monotonic() - cached[0] < VOCABULARY_CACHE_SECONDS:
            return cached[1]
        value_match: Dict[str, Any] = {"$type": "string", "$nin": ["", "-"]}
        pipeline: List[Dict[str, Any]] = []
        if query:
            pattern = re.escape(query)
            pipeline.append({"$match": {field: {"$regex": pattern, "$options": "i"}}})
            value_match = {"$type": "string", "$nin": ["", "-"], "$regex": pattern, "$options": "i"}
        pipeline += [
            {"$project": {"_id": 0, "value": f"${field}"}},
            {"$unwind": "$value"},
            {"$match": {"value": value_match}},
            {"$group": {"_id": "$value", "count": {"$sum": 1}}},
            {"$sort": {"count": -1, "_id": 1}},
            {"$limit": VOCABULARY_LIMIT * 3},
        ]
        rows = await self.annotations.aggregate(pipeline, maxTimeMS=5000).to_list(length=VOCABULARY_LIMIT * 3)
        values: List[str] = []
        seen = set()
        for row in rows:
            text = " ".join(str(row["_id"]).split())
            if text and text != "-" and text.casefold() not in seen:
                seen.add(text.casefold())
                values.append(text)
            if len(values) == VOCABULARY_LIMIT:
                break
        if len(self._vocabulary_cache) >= VOCABULARY_CACHE_MAX:
            self._vocabulary_cache.clear()
        self._vocabulary_cache[key] = (time.monotonic(), values)
        return values

    async def suggestions(self, tweet_id: str, text: str) -> Dict[str, Any]:
        """Rank vocabulary used by published videos similar to the given title/content."""
        values: Dict[str, List[str]] = {field: [] for field in VOCABULARY_FIELDS}
        text = " ".join(text.split())[:1000]
        if len(text) < SUGGESTION_MIN_TEXT:
            return {"values": values, "available": True, "sources": 0}
        try:
            hits = await self.search.candidates(text, SUGGESTION_DEPTH, exclude_tweet_id=tweet_id)
        except SearchUnavailable:
            logger.warning("Annotation suggestions unavailable: search index not ready", exc_info=True)
            return {"values": values, "available": False, "sources": 0}
        ranks: Dict[str, int] = {}
        for hit in hits:
            ranks.setdefault(hit["tweet_id"], len(ranks))
        if not ranks:
            return {"values": values, "available": True, "sources": 0}
        docs = await self.annotations.find(
            {"tweet_id": {"$in": list(ranks)}, "is_deleted": {"$ne": True}},
        ).sort([("_id", 1)]).to_list(length=SUGGESTION_DEPTH * 4)
        canonical: Dict[str, Dict[str, Any]] = {}
        for doc in docs:
            canonical.setdefault(doc["tweet_id"], doc)
        scores: Dict[str, Dict[str, List[Any]]] = {field: {} for field in VOCABULARY_FIELDS}
        for source_id, doc in canonical.items():
            weight = 1.0 / (ranks[source_id] + 1)
            normalized = normalize_fields(doc) or {}
            for field in VOCABULARY_FIELDS:
                items = normalized.get(field)
                for item in (items if isinstance(items, list) else [items] if items else []):
                    entry = scores[field].setdefault(item.casefold(), [item, 0.0])
                    entry[1] += weight
        for field, limit in SUGGESTION_LIMITS.items():
            ranked = sorted(scores[field].values(), key=lambda entry: (-entry[1], entry[0].casefold()))
            values[field] = [entry[0] for entry in ranked[:limit]]
        return {"values": values, "available": True, "sources": len(canonical)}

    # Operations -----------------------------------------------------------

    async def audit_duplicates(self, limit: int = 50) -> Dict[str, Any]:
        async def duplicates(collection, key: str) -> List[Dict[str, Any]]:
            rows = await collection.aggregate([
                {"$group": {"_id": f"${key}", "count": {"$sum": 1}, "ids": {"$push": "$_id"}}},
                {"$match": {"count": {"$gt": 1}}},
                {"$sort": {"count": -1, "_id": 1}},
            ], allowDiskUse=True).to_list(length=None)
            return rows
        annotation_dups = await duplicates(self.annotations, "tweet_id")
        tweet_dups = await duplicates(self.tweets, "id")
        return {
            "annotation_duplicate_tweet_ids": len(annotation_dups),
            "tweet_duplicate_ids": len(tweet_dups),
            "annotation_examples": [
                {"tweet_id": row["_id"], "count": row["count"], "ids": [str(i) for i in sorted(row["ids"])]}
                for row in annotation_dups[:limit]
            ],
            "tweet_examples": [
                {"id": row["_id"], "count": row["count"], "ids": [str(i) for i in sorted(row["ids"])]}
                for row in tweet_dups[:limit]
            ],
        }

    async def ensure_catalog_unique_indexes(
        self, *, replace_non_unique: bool = False,
    ) -> Dict[str, Any]:
        index_status = await self.catalog_unique_indexes_status()
        if index_status["enforced"]:
            return {
                "annotation_duplicate_tweet_ids": 0,
                "tweet_duplicate_ids": 0,
                "already_enforced": True,
            }

        audit = await self.audit_duplicates()
        if audit["annotation_duplicate_tweet_ids"] or audit["tweet_duplicate_ids"]:
            raise RuntimeError(
                "Refusing to create unique indexes: legacy duplicates exist "
                f"(annotation={audit['annotation_duplicate_tweet_ids']}, tweet={audit['tweet_duplicate_ids']}); "
                "resolve them first"
            )

        for collection, field, index_name in (
            (self.annotations, "tweet_id", "tweet_id_unique"),
            (self.tweets, "id", "id_unique"),
        ):
            expected_key = [(field, 1)]
            indexes = await collection.index_information()
            matching = [
                (name, spec) for name, spec in indexes.items()
                if spec.get("key") == expected_key
            ]
            if any(spec.get("unique") for _, spec in matching):
                continue
            if matching and not replace_non_unique:
                raise RuntimeError(
                    f"{collection.name}.{field} has an existing non-unique index; "
                    "rerun with --replace-non-unique during a maintenance window"
                )

            dropped = []
            for name, spec in matching:
                options = {
                    key: spec[key] for key in (
                        "sparse", "expireAfterSeconds", "partialFilterExpression",
                        "collation", "hidden",
                    ) if key in spec
                }
                if options:
                    raise RuntimeError(
                        f"Cannot safely replace non-unique index {name} with custom options; "
                        "migrate it manually"
                    )
                await collection.drop_index(name)
                dropped.append(name)
            try:
                await collection.create_index(field, unique=True, name=index_name)
            except Exception:
                for name in dropped:
                    await collection.create_index(field, name=name)
                raise

            verified = await collection.index_information()
            if not any(
                spec.get("key") == expected_key and spec.get("unique") is True
                for spec in verified.values()
            ):
                raise RuntimeError(
                    f"MongoDB did not confirm the unique index on {collection.name}.{field}"
                )
        return audit

    async def catalog_unique_indexes_status(self) -> Dict[str, bool]:
        annotations = await self.annotations.index_information()
        tweets = await self.tweets.index_information()
        annotation_enforced = any(
            spec.get("key") == [("tweet_id", 1)] and spec.get("unique") is True
            for spec in annotations.values()
        )
        tweet_enforced = any(
            spec.get("key") == [("id", 1)] and spec.get("unique") is True
            for spec in tweets.values()
        )
        return {
            "annotation": annotation_enforced,
            "tweet": tweet_enforced,
            "enforced": annotation_enforced and tweet_enforced,
        }

    async def archive_and_deduplicate_catalog(self, archive_name: str) -> Dict[str, Any]:
        archive = self.client[self.database_name][archive_name]
        archived_at = utcnow()
        counts_before = {
            self.annotations.name: await self.annotations.count_documents({}),
            self.tweets.name: await self.tweets.count_documents({}),
        }
        plans = []

        for collection, field, keep_latest in (
            (self.annotations, "tweet_id", False),
            (self.tweets, "id", True),
        ):
            groups = await collection.aggregate([
                {"$group": {"_id": f"${field}", "ids": {"$push": "$_id"}, "count": {"$sum": 1}}},
                {"$match": {"count": {"$gt": 1}}},
                {"$sort": {"count": -1, "_id": 1}},
            ], allowDiskUse=True).to_list(length=None)
            for group in groups:
                docs = await collection.find({"_id": {"$in": group["ids"]}}).to_list(length=None)
                if len(docs) != group["count"]:
                    raise RuntimeError(
                        f"{collection.name} duplicate group changed during cleanup planning; "
                        "no documents were removed"
                    )
                docs.sort(key=lambda doc: doc["_id"])
                canonical = docs[-1] if keep_latest else docs[0]
                for doc in docs:
                    if doc["_id"] == canonical["_id"]:
                        continue
                    archive_id = f"{collection.name}:{doc['_id']}"
                    plans.append({
                        "_id": archive_id,
                        "source_collection": collection.name,
                        "duplicate_field": field,
                        "duplicate_value": group["_id"],
                        "canonical_id": canonical["_id"],
                        "archived_at": archived_at,
                        "original_document": doc,
                        "_delete_filter": {"_id": doc["_id"]},
                    })

        archive_docs = [{k: v for k, v in plan.items() if k != "_delete_filter"} for plan in plans]
        archive_ids = [doc["_id"] for doc in archive_docs]
        if archive_docs:
            existing_docs = await archive.find({"_id": {"$in": archive_ids}}).to_list(length=None)
            existing = {doc["_id"]: doc for doc in existing_docs}
            for doc in archive_docs:
                stored = existing.get(doc["_id"])
                if stored is not None and (
                    stored.get("source_collection") != doc["source_collection"]
                    or stored.get("duplicate_field") != doc["duplicate_field"]
                    or stored.get("duplicate_value") != doc["duplicate_value"]
                    or stored.get("canonical_id") != doc["canonical_id"]
                    or stored.get("original_document") != doc["original_document"]
                ):
                    raise RuntimeError(f"Archive entry {doc['_id']} already exists with different content")
            missing = [doc for doc in archive_docs if doc["_id"] not in existing]
            if missing:
                await archive.insert_many(missing, ordered=True)

            verified_docs = await archive.find({"_id": {"$in": archive_ids}}).to_list(length=None)
            verified = {doc["_id"]: doc for doc in verified_docs}
            if len(verified) != len(archive_docs) or any(
                verified[doc["_id"]].get("original_document") != doc["original_document"]
                for doc in archive_docs
            ):
                raise RuntimeError("Duplicate archive verification failed; source documents were not removed")

        delete_by_collection = {
            self.annotations.name: [],
            self.tweets.name: [],
        }
        for plan in plans:
            delete_by_collection[plan["source_collection"]].append(DeleteOne(plan["_delete_filter"]))

        removed = {}
        for collection in (self.annotations, self.tweets):
            operations = delete_by_collection[collection.name]
            if operations:
                result = await collection.bulk_write(operations, ordered=True)
                if result.deleted_count != len(operations):
                    raise RuntimeError(
                        f"Expected to remove {len(operations)} duplicate documents from "
                        f"{collection.name}, removed {result.deleted_count}"
                    )
            removed[collection.name] = len(operations)

        audit = await self.audit_duplicates()
        if audit["annotation_duplicate_tweet_ids"] or audit["tweet_duplicate_ids"]:
            raise RuntimeError(
                "Duplicate documents remain after archival and cleanup "
                f"(annotation={audit['annotation_duplicate_tweet_ids']}, "
                f"tweet={audit['tweet_duplicate_ids']}); all removed documents were archived"
            )

        counts_after = {
            self.annotations.name: await self.annotations.count_documents({}),
            self.tweets.name: await self.tweets.count_documents({}),
        }
        for collection_name, removed_count in removed.items():
            if counts_after[collection_name] != counts_before[collection_name] - removed_count:
                raise RuntimeError(
                    f"{collection_name} document count changed unexpectedly during cleanup; "
                    "removed documents are preserved in the archive"
                )

        await self.ensure_catalog_unique_indexes(replace_non_unique=True)
        return {
            "archive_collection": archive_name,
            "archived_documents": len(archive_docs),
            "removed_documents": removed,
            "document_counts_before": counts_before,
            "document_counts_after": counts_after,
            "duplicates_after_cleanup": audit,
        }


_service: Optional[AnnotationContributionService] = None


def get_annotation_service() -> AnnotationContributionService:
    global _service
    if _service is None:
        from app.config import settings
        from app.database import database

        if database.client is None:
            logger.error("Annotation service requested before MongoDB connection was established")
            raise _error(status.HTTP_503_SERVICE_UNAVAILABLE, "Database is not available")
        _service = AnnotationContributionService(
            database.client,
            settings.atlas_database,
            XApiTweetResolver(settings.x_api_bearer_token, settings.x_api_timeout_seconds),
            settings.annotation_page_size,
            settings.mongo_annotation_collection,
            settings.mongo_tweet_collection,
        )
    return _service