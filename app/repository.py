"""
Video Repository - Clean interface for video data access
"""
from typing import List, Optional, Dict, Any
from app.data_manager import get_data_manager
from app.search import search_service
from app.models import SearchSort
from app.qdrant_store import SearchUnavailable
from app.search_text import TEXT_FIELDS, prepare_search_text
from app.annotations.fields import valid_x_username, normalize_fields
from app.search_filters import SearchFilters, FILTER_FIELDS, matches_filters
from app.people_aliases import PeopleAliasService, clean_name, name_key
import asyncio
import logging
import math
import re
import sys
import time
import random
from datetime import datetime, timedelta, timezone
from bson import ObjectId

logger = logging.getLogger(__name__)


class VideoRepository:
    """
    Video repository providing a clean interface for video data access.
    Delegates to DataManager for cached data and search service for advanced search.
    """
    
    def __init__(self):
        self._data_manager = None
        self._db = None
        self._video_count: Optional[int] = None
        self._video_count_expires = 0.0
        self._video_count_lock = asyncio.Lock()
        self._filter_vocabulary: Optional[Dict[str, List[Dict[str, Any]]]] = None
        self._filter_vocabulary_expires = 0.0
    
    async def _get_data_manager(self):
        """Lazy load data manager instance"""
        if self._data_manager is None:
            self._data_manager = await get_data_manager()
        return self._data_manager

    async def _get_db(self):
        from app.database import get_database
        if self._db is None:
            self._db = await get_database()
        return self._db

    @staticmethod
    def _slug_char_pattern(char: str) -> str:
        """Return regex-safe pattern for a slug char, including Turkish variants."""
        if char == 'c':
            return '[cçCÇ]'
        if char == 'g':
            return '[gğGĞ]'
        if char == 'i':
            return '[iıİIîÎ]'
        if char == 'o':
            return '[oöOÖ]'
        if char == 's':
            return '[sşSŞ]'
        if char == 'u':
            return '[uüUÜûÛ]'
        if char == 'a':
            return '[aAâÂ]'
        return re.escape(char)

    @classmethod
    def _slug_word_to_regex(cls, word: str) -> str:
        """Convert a slug token to fuzzy regex allowing punctuation/space between characters."""
        if not word:
            return ''
        # Allow non-word separators between chars so titles like "11.11'de" match slug token "1111de"
        return r"[^\w_]*".join(cls._slug_char_pattern(ch) for ch in word)
        
    async def _build_video_dict(self, tweet: Dict[str, Any], annotation: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Convert MongoDB documents into the expected dictionary format"""
        annotation = annotation or {}
        fields = normalize_fields({field: annotation.get(field) for field in FILTER_FIELDS})
        assert fields is not None
        username = valid_x_username(tweet.get("author_username"))
        return {
            "tweet_id": tweet.get("id"),
            "title": annotation.get("title", ""),
            "content": annotation.get("content", ""),
            "description": annotation.get("description", ""),
            "people": fields["people"],
            "tags": annotation.get("tags", []),
            "program": fields["program"],
            "music": annotation.get("music", ""),
            "animal": annotation.get("animal", ""),
            "sport": fields["sport"],
            "art": annotation.get("art", []),
            "url": f"https://x.com/{username or 'i'}/status/{tweet.get('id')}",
            "author_username": username,
            "download_link": tweet.get("download_link", ""),
            "views": tweet.get("views") or 0,
            "duration": tweet.get("media_duration") or 0,
            "timestamp": tweet.get("timestamp") or 0,
            "inserted_at": tweet.get("inserted_at") or 0,
            "is_deleted": tweet.get("is_deleted", False)
        }
    
    # Read Operations
    
    async def get_video_by_id(self, tweet_id: str) -> Optional[Dict[str, Any]]:
        """Get a specific video by tweet_id directly from MongoDB"""
        try:
            from app.config import settings
            db = await self._get_db()
            
            tweet = await db[settings.mongo_tweet_collection].find_one({"id": tweet_id, "is_deleted": {"$ne": True}})
            if not tweet:
                return None
                
            annotation = await db[settings.mongo_annotation_collection].find_one({"tweet_id": tweet_id})
            return await self._build_video_dict(tweet, annotation)
            
        except Exception as e:
            logger.error(f"Session ID: 0 -- Error getting video by ID {tweet_id}: {e}")
            raise
    
    async def get_video_by_slug(self, slug: str) -> Optional[Dict[str, Any]]:
        """Get a specific video matching a URL slug dynamically calculated from annotation titles"""
        try:
            from app.config import settings
            db = await self._get_db()
            
            # Since slugs are generated by lowercase, removing special chars and replacing spaces with hyphens:
            # We can convert the slug back into a fuzzy regex pattern to search titles
            # Example: "arda-turan-yillar-icindeki-degisimi" -> matches Arda Turan Yıllar...
            
            # Create a regex pattern that ignores punctuation and spaces,
            # including punctuation that may have been removed inside a token
            words = [word for word in slug.split('-') if word]
            word_patterns = [self._slug_word_to_regex(word) for word in words]
            pattern = ".*?".join(word_patterns)
            
            regex_query = re.compile(pattern, re.IGNORECASE)
            
            # Find the annotation matching this title pattern
            annotation = await db[settings.mongo_annotation_collection].find_one({"title": regex_query})
            
            if annotation and "tweet_id" in annotation:
                tweet = await db[settings.mongo_tweet_collection].find_one({"id": annotation["tweet_id"], "is_deleted": {"$ne": True}})
                if tweet:
                    return await self._build_video_dict(tweet, annotation)
            
            return None
            
        except Exception as e:
            logger.error(f"Session ID: 0 -- Error getting video by slug {slug}: {e}")
            raise
    
    async def get_all_videos(self, skip: int = 0, limit: int = 20) -> List[Dict[str, Any]]:
        """Get all videos with pagination direct from Mongo"""
        try:
            from app.config import settings
            db = await self._get_db()
            
            pipeline = [
                {"$match": {"is_deleted": {"$ne": True}}},
                {"$sort": {"inserted_at": -1, "_id": -1}},
                {"$skip": skip},
                {"$limit": limit},
                {"$lookup": {
                    "from": settings.mongo_annotation_collection,
                    "localField": "id",
                    "foreignField": "tweet_id",
                    "as": "annotation"
                }}
            ]
            
            docs = await db[settings.mongo_tweet_collection].aggregate(pipeline).to_list(length=limit)
            return [await self._build_video_dict(doc, doc.get("annotation", [{}])[0] if doc.get("annotation") else None) for doc in docs]
            
        except Exception as e:
            logger.error(f"Session ID: 0 -- Error getting all videos: {e}")
            raise

    def _sitemap_video_pipeline(self) -> List[Dict[str, Any]]:
        from app.config import settings

        return [
            {
                "$match": {
                    "is_deleted": {"$ne": True},
                    "title": {"$type": "string", "$regex": r"\S"},
                    "tweet_id": {"$type": "string", "$ne": ""},
                }
            },
            {
                "$lookup": {
                    "from": settings.mongo_tweet_collection,
                    "localField": "tweet_id",
                    "foreignField": "id",
                    "as": "tweet",
                    "pipeline": [
                        {"$match": {"is_deleted": {"$ne": True}}},
                        {"$project": {"_id": 0, "id": 1}},
                        {"$limit": 1},
                    ],
                }
            },
            {"$unwind": "$tweet"},
        ]

    async def get_sitemap_videos(self) -> List[Dict[str, str]]:
        from app.config import settings

        db = await self._get_db()
        pipeline = self._sitemap_video_pipeline() + [
            {"$sample": {"size": 1000}},
            {"$project": {"_id": 0, "title": 1}},
        ]
        return await db[settings.mongo_annotation_collection].aggregate(pipeline).to_list(length=1000)

    async def get_public_video_count(self) -> int:
        from app.config import settings

        async with self._video_count_lock:
            if self._video_count is not None and time.monotonic() < self._video_count_expires:
                return self._video_count
            db = await self._get_db()
            pipeline = [
                {"$match": {"is_deleted": {"$ne": True}, "tweet_id": {"$exists": True, "$ne": None}}},
                {"$lookup": {
                    "from": settings.mongo_tweet_collection,
                    "localField": "tweet_id",
                    "foreignField": "id",
                    "as": "tweet",
                }},
                {"$match": {"tweet": {"$elemMatch": {"is_deleted": {"$ne": True}}}}},
                {"$count": "count"},
            ]
            result = await db[settings.mongo_annotation_collection].aggregate(
                pipeline, maxTimeMS=20000
            ).to_list(length=1)
            self._video_count = result[0]["count"] if result else 0
            self._video_count_expires = time.monotonic() + 900
            return self._video_count
    
    @staticmethod
    def _random_recent_match(now: datetime, days: int) -> Dict[str, Any]:
        cutoff = now - timedelta(days=days)
        date_range = {"$gte": cutoff, "$lte": now}
        missing_updated = {"$ne": [{"$type": "$updated_at"}, "date"]}
        missing_created = {"$ne": [{"$type": "$created_at"}, "date"]}
        publication_date = {"$cond": [
            {"$eq": [{"$type": "$updated_at"}, "date"]}, "$updated_at",
            {"$cond": [
                {"$eq": [{"$type": "$created_at"}, "date"]}, "$created_at",
                {"$convert": {"input": "$_id", "to": "date", "onError": None, "onNull": None}},
            ]},
        ]}
        # Keep indexable ranges outside $expr; malformed legacy dates fall back.
        return {"$expr": {"$and": [
            {"$gte": [publication_date, cutoff]}, {"$lte": [publication_date, now]},
        ]}, "$or": [
            {"updated_at": date_range},
            {"$expr": missing_updated, "created_at": date_range},
            {"$expr": {"$and": [missing_updated, missing_created]},
             "_id": {"$gte": ObjectId.from_datetime(cutoff),
                     "$lt": ObjectId.from_datetime(now + timedelta(seconds=1))}},
        ]}

    @staticmethod
    def _random_tweet_stages() -> List[Dict[str, Any]]:
        from app.config import settings
        return [
            {"$lookup": {
                "from": settings.mongo_tweet_collection,
                "localField": "tweet_id", "foreignField": "id", "as": "tweet",
                "pipeline": [{"$match": {"is_deleted": {"$ne": True}}}, {"$limit": 1}],
            }},
            {"$unwind": "$tweet"},
        ]

    async def _sample_random_annotation(
        self, excluded: List[str], recent: Optional[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        from app.config import settings
        db = await self._get_db()
        collection = db[settings.mongo_annotation_collection]
        eligible: Dict[str, Any] = {
            "is_deleted": {"$ne": True},
            "tweet_id": {"$exists": True, "$ne": None, "$nin": excluded},
        }
        if recent is not None:
            eligible.update(recent)
        join = self._random_tweet_stages()
        # Rejection sampling keeps the random cursor even when most records are recent.
        prefix = [{"$sample": {"size": 64}}, {"$match": eligible}]
        docs = await collection.aggregate(
            prefix + join + [{"$limit": 1}], maxTimeMS=5000,
        ).to_list(length=1)
        if not docs and recent is not None:
            docs = await collection.aggregate(
                [{"$match": eligible}, {"$sample": {"size": 64}}] + join + [{"$limit": 1}],
                maxTimeMS=5000,
            ).to_list(length=1)
        if not docs:
            # A rejected sample is not proof of an empty eligible archive.
            logger.info("Random sample exhausted; checking eligible pool recent=%s", recent is not None)
            docs = await collection.aggregate(
                [{"$match": eligible}] + join + [{"$sample": {"size": 1}}],
                maxTimeMS=5000,
            ).to_list(length=1)
        return docs[0] if docs else None

    async def get_random_video(self, exclude_ids: Optional[List[str]] = None) -> Optional[Dict[str, Any]]:
        """70% recent annotation updates / 30% archive; never use engagement.

        Dates prefer updated_at (approval), then created_at, then legacy ObjectId.
        Empty recent pools fall back to the archive. When exclusions exhaust it,
        release only the oldest still-eligible seen ID. Database failures propagate.
        """
        from app.config import settings
        excluded = list(dict.fromkeys(exclude_ids or []))[-50:]
        doc = None
        if random.random() < settings.random_recent_probability:
            recent = self._random_recent_match(datetime.now(timezone.utc), settings.random_recent_days)
            doc = await self._sample_random_annotation(excluded, recent)
        if doc is None:
            doc = await self._sample_random_annotation(excluded, None)
        if doc is None and excluded:
            db = await self._get_db()
            docs = await db[settings.mongo_annotation_collection].aggregate(
                [{"$match": {"is_deleted": {"$ne": True}, "tweet_id": {"$in": excluded}}}]
                + self._random_tweet_stages()
                + [{"$set": {"seen_order": {"$indexOfArray": [excluded, "$tweet_id"]}}},
                   {"$sort": {"seen_order": 1, "_id": 1}}, {"$limit": 1}],
                maxTimeMS=5000,
            ).to_list(length=1)
            doc = docs[0] if docs else None
            if doc is not None:
                logger.info("Random exclusions exhausted; releasing oldest eligible seen ID")
        if doc:
            for field in ("updated_at", "created_at"):
                if doc.get(field) is not None and not isinstance(doc[field], datetime):
                    logger.warning("Invalid annotation date field=%s tweet_id=%s; using legacy fallback",
                                   field, doc.get("tweet_id"))
            return await self._build_video_dict(doc["tweet"], doc)
        return None
    
    async def get_latest_videos(self, skip: int = 0, limit: int = 20) -> List[Dict[str, Any]]:
        """Get latest videos sorted by insertion time direct from Mongo"""
        try:
            return await self.get_all_videos(skip, limit)
        except Exception as e:
            logger.error(f"Session ID: 0 -- Error getting latest videos: {e}")
            raise

    async def get_videos_by_ids(self, tweet_ids: List[str]) -> List[Dict[str, Any]]:
        """Resolve active tweet IDs and preserve the caller's preferred order."""
        if not tweet_ids:
            return []
        db = await self._get_db()
        from app.config import settings
        docs = await db[settings.mongo_tweet_collection].aggregate([
            {"$match": {"id": {"$in": tweet_ids}, "is_deleted": {"$ne": True}}},
            {"$lookup": {
                "from": settings.mongo_annotation_collection,
                "localField": "id",
                "foreignField": "tweet_id",
                "as": "annotation",
                "pipeline": [
                    {"$match": {"is_deleted": {"$ne": True}}},
                    {"$sort": {"_id": 1}},
                    {"$limit": 1},
                ],
            }},
            {"$match": {"annotation.0": {"$exists": True}}},
        ], maxTimeMS=5000).to_list(length=len(tweet_ids))
        by_id = {doc["id"]: doc for doc in docs}
        videos = []
        for tweet_id in tweet_ids:
            doc = by_id.get(tweet_id)
            if doc:
                videos.append(await self._build_video_dict(doc, doc["annotation"][0]))
        return videos
    
    async def get_popular_videos(self, days: int = 7, limit: int = 20, since: Optional[int] = None) -> List[Dict[str, Any]]:
        """Get popular videos based on views from MongoDB"""
        try:
            import time
            from app.config import settings
            db = await self._get_db()
            
            cutoff_timestamp = since if since is not None else int(time.time()) - (days * 24 * 60 * 60)
            
            pipeline = [
                {"$match": {
                    "is_deleted": {"$ne": True}, 
                    "timestamp": {"$gte": cutoff_timestamp}
                }},
                {"$sort": {"views": -1}},
                {"$limit": limit},
                {"$lookup": {
                    "from": settings.mongo_annotation_collection,
                    "localField": "id",
                    "foreignField": "tweet_id",
                    "as": "annotation"
                }}
            ]
            
            docs = await db[settings.mongo_tweet_collection].aggregate(pipeline).to_list(length=limit)
            return [await self._build_video_dict(doc, doc.get("annotation", [{}])[0] if doc.get("annotation") else None) for doc in docs]
            
        except Exception as e:
            logger.error(f"Session ID: 0 -- Error getting popular videos: {e}")
            raise
    
    async def search_videos(
        self, 
        query: str, 
        page: int = 1, 
        limit: int = 20,
        use_reranking: Optional[bool] = None,
        session_id: str = "0",
        sort: SearchSort = "relevance",
        filters: Optional[SearchFilters] = None,
    ) -> Dict[str, Any]:
        if sort not in ("relevance", "newest", "popular"):
            raise ValueError("Invalid search sort")
        from app.config import settings
        active = filters.active() if filters else {}
        if not query.strip() and not active:
            raise ValueError("A query or filter is required")
        expanded = await self._expand_filters(active) if active else None
        return await self._search(query, page, limit, session_id=session_id, sort=sort, filters=expanded)

    async def _expand_filters(self, filters: Dict[str, List[str]]) -> Dict[str, List[str]]:
        result = {}
        aliases = PeopleAliasService(await self._get_db()) if "people" in filters else None
        for field, values in filters.items():
            expanded = []
            for value in values:
                expanded.extend(await aliases.expand_filter_names(value)
                                if field == "people" and aliases is not None else [name_key(value)])
            result[field] = list(dict.fromkeys(expanded))
        return result

    async def _public_filter_documents(self) -> List[Dict[str, Any]]:
        from app.config import settings
        db = await self._get_db()
        docs = await db[settings.mongo_annotation_collection].aggregate([
            {"$match": {"is_deleted": {"$ne": True}, "tweet_id": {"$type": "string"}}},
            {"$sort": {"_id": 1}},
            {"$lookup": {
                "from": settings.mongo_tweet_collection, "localField": "tweet_id",
                "foreignField": "id", "as": "tweet",
                "pipeline": [{"$match": {"is_deleted": {"$ne": True}}},
                             {"$project": {"_id": 0, "id": 1}}, {"$limit": 1}],
            }},
            {"$unwind": "$tweet"},
            {"$project": {"_id": 0, "tweet_id": 1, **{field: 1 for field in FILTER_FIELDS}}},
        ], maxTimeMS=20000).to_list(length=None)
        unique = {}
        for doc in docs:
            unique.setdefault(doc["tweet_id"], doc)
        return list(unique.values())

    async def _filter_candidate_ids(self, filters: Dict[str, List[str]]) -> List[str]:
        from app.config import settings
        db = await self._get_db()
        match = {"is_deleted": {"$ne": True}, "tweet_id": {"$type": "string"}}
        for field, values in filters.items():
            mongo_values: List[Any] = list(values)
            for value in values:
                parts = value.split()
                if parts:
                    pattern = r"^\s*" + r"\s+".join(map(re.escape, parts)) + r"\s*$"
                    mongo_values.append(re.compile(pattern, re.IGNORECASE))
            match[field] = {"$in": mongo_values}

        # Collation broadens candidates; matches_filters preserves exact normalized semantics.
        cursor = db[settings.mongo_annotation_collection].aggregate([
            {"$match": match},
            {"$sort": {"_id": 1}},
            {"$project": {"_id": 0, "tweet_id": 1, **{field: 1 for field in FILTER_FIELDS}}},
        ], maxTimeMS=20000, collation={"locale": "en", "strength": 1, "normalization": True})
        seen = set()
        ids = []
        async for doc in cursor:
            tweet_id = doc["tweet_id"]
            if tweet_id not in seen:
                seen.add(tweet_id)
                if matches_filters(doc, filters):
                    ids.append(tweet_id)
        return ids

    async def get_filter_vocabulary(
        self, field: str, query: str = "", page: int = 1, limit: int = 20,
    ) -> Dict[str, Any]:
        from app.config import settings
        if field not in FILTER_FIELDS or page < 1 or not 1 <= limit <= 50:
            raise ValueError("Invalid filter vocabulary request")
        if self._filter_vocabulary is None or time.monotonic() >= self._filter_vocabulary_expires:
            documents = await self._public_filter_documents()
            vocabulary = {}
            for label_field in FILTER_FIELDS:
                entries = {}
                for document in documents:
                    normalized = normalize_fields(document)
                    assert normalized is not None
                    for value in normalized[label_field]:
                        key = name_key(value)
                        entry = entries.setdefault(key, {"value": clean_name(value), "ids": set(), "names": [key]})
                        entry["ids"].add(document["tweet_id"])
                if label_field == "people":
                    db = await self._get_db()
                    groups = await db["people_alias"].find(
                        {}, {"_id": 0, "canonical_name": 1, "names": 1},
                    ).to_list(length=None)
                    for group in groups:
                        ids = set().union(*(entries.get(name, {}).get("ids", set()) for name in group["names"]))
                        for name in group["names"]:
                            entries.pop(name, None)
                        if ids:
                            entries[name_key(group["canonical_name"])] = {
                                "value": group["canonical_name"], "ids": ids, "names": group["names"],
                            }
                vocabulary[label_field] = sorted([
                    {"value": entry["value"], "count": len(entry["ids"]), "names": entry["names"]}
                    for entry in entries.values()
                ], key=lambda entry: name_key(entry["value"]))
            self._filter_vocabulary = vocabulary
            self._filter_vocabulary_expires = time.monotonic() + 300
        prefix = name_key(query)
        items = [item for item in self._filter_vocabulary[field]
                 if any(name.startswith(prefix) for name in item["names"])]
        start = (page - 1) * limit
        return {
            "field": field, "items": [
                {"value": item["value"], "count": item["count"]} for item in items[start:start + limit]
            ], "total": len(items), "has_more": start + limit < len(items),
        }

    @staticmethod
    def _sort_search_videos(
        videos: List[Dict[str, Any]], hits: List[Dict[str, Any]], sort: SearchSort,
    ) -> List[Dict[str, Any]]:
        """Normalize hybrid by max, dates by range, and log views by max within the fixed pool."""
        scores = {}
        for hit in hits:
            score = hit.get("score")
            if (isinstance(score, bool) or not isinstance(score, (int, float))
                    or not math.isfinite(score) or score < 0):
                logger.error("Invalid hybrid search score tweet_id=%s", hit["tweet_id"])
                raise SearchUnavailable("Invalid hybrid search score")
            tid = str(hit["tweet_id"])
            scores[tid] = max(scores.get(tid, 0.0), score)

        def number(video: Dict[str, Any], field: str) -> float:
            value = video.get(field)
            if value is None or value == "":
                return 0.0
            try:
                result = float(value)
            except (TypeError, ValueError):
                logger.warning("Invalid search metric field=%s tweet_id=%s", field, video["tweet_id"])
                return 0.0
            if not math.isfinite(result) or result < 0:
                logger.warning("Invalid search metric field=%s tweet_id=%s", field, video["tweet_id"])
                return 0.0
            return result

        metrics = [
            (video, scores[str(video["tweet_id"])],
             number(video, "timestamp") or number(video, "inserted_at"), number(video, "views"))
            for video in videos
        ]
        dates = [date for _, _, date, _ in metrics if date > 0]
        earliest, latest = (min(dates), max(dates)) if dates else (0.0, 0.0)
        max_score = max((score for _, score, _, _ in metrics), default=0.0) or 1.0
        max_views = max((views for _, _, _, views in metrics), default=0.0)
        ranked = []
        for video, hybrid, date, views in metrics:
            freshness = ((date - earliest) / (latest - earliest) if latest > earliest
                         else 1.0) if date > 0 else 0.0
            popularity = math.log1p(views) / math.log1p(max_views) if max_views > 0 else 0.0
            score = 0.90 * hybrid / max_score + 0.05 * freshness + 0.05 * popularity
            primary = {"relevance": score, "newest": date, "popular": views}[sort]
            ranked.append((primary, hybrid, str(video["tweet_id"]), {**video, "score": score}))
        return [video for _, _, _, video in sorted(ranked, key=lambda item: (-item[0], -item[1], item[2]))]

    async def _hydrate_hits(self, hits: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        from app.config import settings
        db = await self._get_db()
        ids = [hit["tweet_id"] for hit in hits]
        if not ids:
            return []
        docs = await db[settings.mongo_annotation_collection].aggregate([
            {"$match": {"tweet_id": {"$in": ids}, "is_deleted": {"$ne": True}}},
            {"$sort": {"_id": 1}},
            {"$lookup": {
                "from": settings.mongo_tweet_collection,
                "localField": "tweet_id", "foreignField": "id", "as": "tweet",
                "pipeline": [
                    {"$match": {"is_deleted": {"$ne": True}}},
                    {"$project": {
                        "_id": 0, "id": 1, "download_link": 1, "views": 1,
                        "media_duration": 1, "timestamp": 1, "inserted_at": 1, "is_deleted": 1,
                    }},
                    {"$limit": 1},
                ],
            }},
            {"$unwind": "$tweet"},
            {"$match": {"tweet.is_deleted": {"$ne": True}}},
        ]).to_list(length=None)
        videos = {}
        for doc in docs:
            tid = str(doc["tweet_id"])
            if tid not in videos:
                videos[tid] = await self._build_video_dict(doc["tweet"], doc)
        return [videos[tid] for tid in dict.fromkeys(ids) if tid in videos]

    async def _search(
        self, query: str, page: int, limit: int,
        exclude_tweet_id: Optional[str] = None, session_id: str = "0",
        sort: Optional[SearchSort] = None,
        filters: Optional[Dict[str, List[str]]] = None,
    ) -> Dict[str, Any]:
        if page < 1 or limit < 1:
            raise ValueError("page and limit must be positive")
        skip = (page - 1) * limit
        needed = skip + limit + 1
        depth = needed
        from app.config import settings
        max_depth = settings.search_max_candidates
        if not query.strip():
            return await self._keyword_search(
                "", page, limit, filters=filters, sort=sort, fallback_used=False,
            )
        queries = [query] if exclude_tweet_id else await self._alias_queries(query)
        search_options = {"filters": filters} if filters else {}
        try:
            if sort is not None:
                # A fixed retrieval window prevents page-dependent score normalization.
                depth = min(500, max_depth // len(queries))
                if depth < 1:
                    raise SearchUnavailable("Expanded search candidate budget exceeded")
                hits = (await search_service.alias_candidates(queries, depth, exclude_tweet_id, **search_options)
                        if len(queries) > 1 else await search_service.candidates(query, depth, exclude_tweet_id, **search_options))
                videos = await self._hydrate_hits(hits)
                if filters:
                    videos = [video for video in videos if matches_filters(video, filters)]
                videos = self._sort_search_videos(videos, hits, sort)
                return {
                    "videos": videos[skip:skip + limit], "total": len(videos),
                    "has_more": len(videos) > skip + limit,
                    "total_is_exact": False, "search_backend": "qdrant",
                    "fallback_used": False, "page": page, "limit": limit,
                    "candidate_limit": depth,
                }
            if depth > max_depth:
                raise SearchUnavailable(f"Search candidate budget exceeded ({max_depth})")
            while True:
                hits = (await search_service.alias_candidates(queries, depth, exclude_tweet_id, **search_options)
                        if len(queries) > 1 else await search_service.candidates(query, depth, exclude_tweet_id, **search_options))
                videos = await self._hydrate_hits(hits)
                if filters:
                    videos = [video for video in videos if matches_filters(video, filters)]
                if len(videos) >= needed or len(hits) < depth:
                    break
                if depth >= max_depth:
                    raise SearchUnavailable(f"Search hydration exhausted candidate budget ({max_depth})")
                depth = min(depth * 2, max_depth)
            return {
                "videos": videos[skip:skip + limit], "total": len(videos),
                "has_more": len(videos) > skip + limit,
                "total_is_exact": False, "search_backend": "qdrant",
                "fallback_used": False, "page": page, "limit": limit,
            }
        except SearchUnavailable:
            logger.warning(
                "Session ID: %s -- search_backend=mongodb fallback_used=true",
                session_id, exc_info=True,
            )
            return await self._keyword_search(
                query, page, limit, exclude_tweet_id, queries=queries, sort=sort, filters=filters,
            )

    async def _alias_queries(self, query: str) -> List[str]:
        from app.people_aliases import PeopleAliasService
        return await PeopleAliasService(await self._get_db()).expand(query)

    async def _keyword_search(
        self, query: str, page: int, limit: int, exclude_tweet_id: Optional[str] = None,
        *, queries: Optional[List[str]] = None,
        sort: Optional[SearchSort] = None,
        filters: Optional[Dict[str, List[str]]] = None,
        fallback_used: bool = True,
    ) -> Dict[str, Any]:
        from app.config import settings
        db = await self._get_db()
        terms = query.split() if exclude_tweet_id else (queries or [query])
        match: Dict[str, Any] = {"is_deleted": {"$ne": True}}
        if query.strip():
            match["$or"] = [
                {field: re.compile(re.escape(term), re.IGNORECASE)}
                for field in TEXT_FIELDS for term in terms
            ]
        if exclude_tweet_id:
            match["tweet_id"] = {"$ne": exclude_tweet_id}
        if filters:
            ids = await self._filter_candidate_ids(filters)
            match.setdefault("tweet_id", {})["$in"] = ids
        skip = (page - 1) * limit
        pipeline = [
            {"$match": match},
            {"$project": {"tweet_id": 1}},
            {"$lookup": {
                "from": settings.mongo_tweet_collection,
                "localField": "tweet_id", "foreignField": "id", "as": "tweet",
                "pipeline": [
                    {"$match": {"is_deleted": {"$ne": True}}},
                    {"$project": {"_id": 0, "id": 1, "is_deleted": 1, "timestamp": 1, "inserted_at": 1, "views": 1}},
                    {"$limit": 1},
                ],
            }},
            {"$unwind": "$tweet"},
            {"$match": {"tweet.is_deleted": {"$ne": True}}},
            {"$group": {"_id": "$tweet_id", **{
                field: {"$first": f"$tweet.{field}"} for field in ("timestamp", "inserted_at", "views")
            }}},
        ]
        order = {"_id": 1}
        metric_fields = ("views",) if sort == "popular" else ("timestamp", "inserted_at") if sort == "newest" else ()
        if metric_fields:
            pipeline.append({"$set": {
                f"_rank_{field}": {"$convert": {
                    "input": {"$cond": [{"$eq": [f"${field}", ""]}, 0, f"${field}"]},
                    "to": "double", "onError": None, "onNull": 0,
                }}
                for field in metric_fields
            }})
            valid = {field: {"$and": [
                {"$gte": [f"$_rank_{field}", 0]},
                {"$lte": [f"$_rank_{field}", sys.float_info.max]},
            ]} for field in metric_fields}
            pipeline.append({"$set": {
                "_rank_invalid": {"$not": [{"$and": list(valid.values())}]},
                **{f"_rank_{field}": {"$cond": [valid[field], f"$_rank_{field}", 0]} for field in metric_fields},
            }})
            if sort == "newest":
                pipeline.append({"$set": {"_rank_date": {"$cond": [
                    {"$gt": ["$_rank_timestamp", 0]}, "$_rank_timestamp", "$_rank_inserted_at",
                ]}}})
            order = {"_rank_views" if sort == "popular" else "_rank_date": -1, "_id": 1}
        facet = {
            "videos": [{"$sort": order}, {"$skip": skip}, {"$limit": limit}],
            "count": [{"$count": "total"}],
        }
        if metric_fields:
            facet["invalid_metrics"] = [
                {"$match": {"_rank_invalid": True}},
                {"$count": "total"},
            ]
        pipeline.append({"$facet": facet})
        result = await db[settings.mongo_annotation_collection].aggregate(pipeline, allowDiskUse=True).to_list(length=1)
        data = result[0] if result else {"videos": [], "count": [], "invalid_metrics": []}
        if metric_fields and data["invalid_metrics"]:
            logger.warning("Invalid keyword search metrics documents=%s", data["invalid_metrics"][0]["total"])
        total = data["count"][0]["total"] if data["count"] else 0
        videos = await self._hydrate_hits([{"tweet_id": str(doc["_id"])} for doc in data["videos"]])
        if filters:
            videos = [video for video in videos if matches_filters(video, filters)]
        return {
            "videos": videos,
            "total": total, "has_more": skip + limit < total,
            "total_is_exact": True, "search_backend": "mongodb",
            "fallback_used": fallback_used, "page": page, "limit": limit,
        }
    
    async def get_suggestions(self) -> Dict[str, List[str]]:
        """Get recent, nonempty tag-cloud values using the updated_at index."""
        try:
            import time
            from app.annotations.fields import LIST_FIELDS
            from app.config import settings
            db = await self._get_db()
            
            # Memory cache on repository level
            if not hasattr(self, '_suggestions_cache_time'):
                self._suggestions_cache_time = 0
            if not hasattr(self, '_suggestions'):
                self._suggestions = None
                
            # Serve from cache if < 5 mins
            if self._suggestions and time.time() - self._suggestions_cache_time < 300:
                return self._suggestions

            coll = db[settings.mongo_annotation_collection]
            async def recent_values(field: str) -> List[str]:
                cursor = coll.aggregate([
                    {"$match": {"is_deleted": {"$ne": True}, field: {"$regex": r"\S"}}},
                    {"$sort": {"updated_at": -1}},
                    {"$project": {"_id": 0, field: 1}},
                ], hint="annotation_updated_at", maxTimeMS=5000, batchSize=10)
                values: List[str] = []
                seen = set()
                try:
                    async for doc in cursor:
                        fields = normalize_fields(doc)
                        assert fields is not None
                        for value in fields[field]:
                            key = value.casefold()
                            if key in seen:
                                continue
                            seen.add(key)
                            values.append(value)
                            if len(values) >= 2:
                                break
                        if len(values) >= 2:
                            break
                finally:
                    await cursor.close()
                return values

            results = await asyncio.gather(*(recent_values(field) for field in LIST_FIELDS))
            suggestions = dict(zip(LIST_FIELDS, results))
            
            self._suggestions = suggestions
            self._suggestions_cache_time = time.time()
            return suggestions
            
        except Exception as e:
            logger.error(f"Session ID: 0 -- Error getting suggestions: {e}")
            raise
    
    async def get_stats(self) -> Dict[str, Any]:
        """Get repository statistics"""
        try:
            data_manager = await self._get_data_manager()
            return data_manager.get_stats()
        except Exception as e:
            logger.error(f"Session ID: 0 -- Error getting stats: {e}")
            return {"error": str(e)}
    
    async def find_similar_videos(
        self,
        tweet_id: str,
        limit: int = 10,
        use_reranking: Optional[bool] = None,
        session_id: str = "0"
    ) -> Dict[str, Any]:
        videos = await self._hydrate_hits([{"tweet_id": tweet_id}])
        query_text = prepare_search_text(videos[0]) if videos else ""
        if not query_text:
            logger.info("Session ID: %s -- No searchable source video %s", session_id, tweet_id)
            return {
                "videos": [], "total": 0, "has_more": False, "total_is_exact": True,
                "search_backend": "qdrant", "fallback_used": False,
            }
        return await self._search(query_text, 1, limit, tweet_id, session_id)
    
# Global repository instance
_video_repository: Optional[VideoRepository] = None


async def get_video_repository() -> VideoRepository:
    """Get the global video repository instance"""
    global _video_repository
    if _video_repository is None:
        _video_repository = VideoRepository()
    return _video_repository
