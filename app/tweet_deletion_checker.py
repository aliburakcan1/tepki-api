"""
Tweet Deletion Checker Service

Visits tweets (not annotations) by a schedule persisted on each tweet document:

    deletion_check: {next_at, last_at, last_status, error_count, deleted_since_candidate}

Never-checked tweets sort first, progress survives restarts, deletion needs two
consecutive confirmations, and the checker writes MongoDB only; the Qdrant change-stream
consumer propagates `is_deleted` transitions to search.
"""

import asyncio
import logging
import random
import string
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

import aiohttp
from pymongo import ReturnDocument
from pymongo.errors import DuplicateKeyError

from app.config import settings
from app.database import get_database

logger = logging.getLogger(__name__)

LEASE_KEY = "tweet-deletion-checker"
LEASE_TTL = timedelta(minutes=5)
LEASE_RENEW_SECONDS = 60
BATCH_SIZE = 100
IDLE_SLEEP_SECONDS = 60
BACKLOG_REFRESH_SECONDS = 600
OUTAGE_THRESHOLD = 5
OUTAGE_MAX_PAUSE_SECONDS = 900
SCHEDULE_INDEX = "deletion_check_next_at"


def _record_event(event_type: str, params: Dict[str, Any]):
    try:
        import newrelic.agent
        newrelic.agent.record_custom_event(event_type, {
            **params, "app_env": settings.app_env, "db_name": settings.atlas_database,
        })
    except Exception:
        pass


class TweetDeletionChecker:
    def __init__(self):
        self.db = None
        self.enabled = False
        self.running = False
        self.check_task: Optional[asyncio.Task] = None
        self.check_interval = settings.deletion_check_interval_seconds
        self.owner = str(uuid4())
        self.role = "idle"
        self.paused_until = 0.0
        self.pause_reason: Optional[str] = None
        self.consecutive_failures = 0
        self.due_backlog: Optional[int] = None
        self._backlog_at = 0.0
        self._last_renew = 0.0

        self.api_base_url = "https://cdn.syndication.twimg.com/tweet-result"
        self.api_features = (
            "tfw_timeline_list%3A%3Btfw_follower_count_sunset%3Atrue%3Btfw_tweet_edit_backend%3Aon%3B"
            "tfw_refsrc_session%3Aon%3Btfw_fosnr_soft_interventions_enabled%3Aon%3B"
            "tfw_mixed_media_15897%3Atreatment%3Btfw_experiments_cookie_expiration%3A1209600%3B"
            "tfw_show_birdwatch_pivots_enabled%3Aon%3Btfw_duplicate_scribes_to_settings%3Aon%3B"
            "tfw_use_profile_image_shape_enabled%3Aon%3Btfw_video_hls_dynamic_manifests_15082%3Atrue_bitrate%3B"
            "tfw_legacy_timeline_sunset%3Atrue%3Btfw_tweet_edit_frontend%3Aon"
        )
        self._session: Optional[aiohttp.ClientSession] = None

        self.stats = {
            "total_checked": 0,
            "total_deleted": 0,
            "total_revived": 0,
            "total_candidates": 0,
            "total_errors": 0,
            "total_rate_limited": 0,
            "last_check_time": None,
            "last_deleted_tweet_id": None,
        }

    async def initialize(self, database: Any = None):
        self.db = database if database is not None else await get_database()
        await self.db[settings.mongo_tweet_collection].create_index(
            [("deletion_check.next_at", 1), ("_id", 1)], name=SCHEDULE_INDEX,
        )
        self._session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=10),
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
                "Accept": "application/json",
                "Accept-Language": "en-US,en;q=0.9",
            },
        )
        self.enabled = True
        logger.info("Session ID: 0 -- Tweet deletion checker initialized")

    # ------------------------------------------------------------------ remote check

    async def _check_tweet(self, tweet_id: str) -> Dict[str, Any]:
        """Return {"status": "active" | "deleted" | "error" | "rate_limited", ...}."""
        try:
            if self._session is None:
                return {"status": "error", "error": "HTTP session not initialized"}
            token = "".join(random.choices(string.ascii_lowercase + string.digits, k=10))
            url = f"{self.api_base_url}?features={self.api_features}&id={tweet_id}&lang=en&token={token}"
            async with self._session.get(url) as response:
                if response.status == 404:
                    return {"status": "deleted", "reason": "Tweet not found (404)"}
                if response.status == 429:
                    return {"status": "rate_limited", "retry_after": self._retry_after(response.headers)}
                if response.status != 200:
                    return {"status": "error", "error": f"HTTP {response.status}",
                            "transient": response.status >= 500}
                try:
                    data = await response.json()
                except Exception as exc:
                    return {"status": "error", "error": f"JSON parse error: {exc}"}
        except asyncio.TimeoutError:
            return {"status": "error", "error": "Request timeout", "transient": True}
        except aiohttp.ClientError as exc:
            return {"status": "error", "error": f"Client error: {exc}", "transient": True}
        except Exception as exc:
            logger.error(f"Session ID: 0 -- Error checking tweet {tweet_id}: {exc}")
            return {"status": "error", "error": str(exc)}
        return self._classify(tweet_id, data)

    @staticmethod
    def _retry_after(headers) -> int:
        try:
            return max(1, int(headers.get("Retry-After")))
        except (TypeError, ValueError):
            return settings.deletion_check_rate_limit_pause_seconds

    @staticmethod
    def _classify(tweet_id: str, data: Dict[str, Any]) -> Dict[str, Any]:
        typename = data.get("__typename", "")
        if typename == "TweetTombstone":
            return {"status": "deleted", "reason": "Tweet is a tombstone (deleted)"}
        if typename and typename != "Tweet":
            logger.warning(f"Session ID: 0 -- Tweet {tweet_id} has unknown typename: {typename}")

        entities = data.get("entities") or {}
        extended = (data.get("extended_entities") or {}).get("media") or []
        has_video = (
            any("/video/" in m.get("expanded_url", "") for m in entities.get("media") or [])
            or any("/video/" in u.get("expanded_url", "") for u in entities.get("urls") or [])
            or any(d.get("type") in ("video", "animated_gif") for d in data.get("mediaDetails") or [])
            or data.get("video") is not None
            or any(m.get("type") in ("video", "animated_gif") for m in extended)
        )
        if not has_video:
            return {"status": "deleted", "reason": "Tweet has no video URL"}
        return {"status": "active"}

    # ------------------------------------------------------------------ schedule

    @staticmethod
    def _jitter(seconds: float) -> float:
        return seconds * random.uniform(0.9, 1.1)

    @staticmethod
    def _is_new(doc: Dict[str, Any], now: datetime) -> bool:
        inserted_at = doc.get("inserted_at")
        if isinstance(inserted_at, datetime):
            inserted_at = inserted_at.replace(tzinfo=inserted_at.tzinfo or timezone.utc).timestamp()
        if not isinstance(inserted_at, (int, float)):
            return False
        return now.timestamp() - inserted_at < settings.deletion_check_new_tweet_seconds

    async def _has_active_annotation(self, tweet_id: str) -> bool:
        return await self.db[settings.mongo_annotation_collection].find_one(
            {"tweet_id": tweet_id, "is_deleted": {"$ne": True}}, {"_id": 1},
        ) is not None

    def _plan_update(
        self, doc: Dict[str, Any], result: Dict[str, Any], now: datetime, visible: bool,
    ) -> Tuple[Dict[str, Any], Optional[str]]:
        """Build the single update for this check and the state transition it causes, if any."""
        check = doc.get("deletion_check") or {}
        candidate = check.get("deleted_since_candidate")
        error_count = int(check.get("error_count") or 0)
        currently_deleted = doc.get("is_deleted") is True
        status = result["status"]
        set_fields: Dict[str, Any] = {}
        unset_fields: Dict[str, str] = {}
        transition = None

        if status == "active":
            candidate, error_count = None, 0
            if currently_deleted:
                set_fields["is_deleted"] = False
                unset_fields = {"deleted_at": "", "deletion_reason": ""}
                transition = "revived"
            if self._is_new(doc, now):
                interval = settings.deletion_check_new_interval_seconds
            elif visible:
                interval = settings.deletion_check_visible_interval_seconds
            else:
                interval = settings.deletion_check_hidden_interval_seconds
        elif status == "deleted":
            error_count = 0
            if currently_deleted:
                candidate = None
                interval = settings.deletion_check_deleted_interval_seconds
            elif candidate is not None:
                set_fields.update({
                    "is_deleted": True, "deleted_at": now,
                    "deletion_reason": result.get("reason", "Unknown"),
                })
                candidate = None
                transition = "deleted"
                interval = settings.deletion_check_deleted_interval_seconds
            else:
                candidate = now
                transition = "candidate"
                interval = settings.deletion_check_candidate_interval_seconds
        else:
            # Errors never change is_deleted; a pending candidate survives until a real answer.
            error_count += 1
            interval = min(
                settings.deletion_check_error_base_seconds * (2 ** (error_count - 1)),
                settings.deletion_check_error_max_seconds,
            )

        set_fields["deletion_check"] = {
            "next_at": now + timedelta(seconds=self._jitter(interval)),
            "last_at": now,
            "last_status": status,
            "error_count": error_count,
            "deleted_since_candidate": candidate,
        }
        update: Dict[str, Any] = {"$set": set_fields}
        if unset_fields:
            update["$unset"] = unset_fields
        return update, transition

    def _due_query(self, now: datetime) -> Dict[str, Any]:
        # Missing/null next_at sorts first, so never-checked tweets need no backfill.
        return {
            "deletion_check.next_at": {"$not": {"$gt": now}},
            "id": {"$type": "string", "$ne": ""},
        }

    async def _due_batch(self, now: datetime) -> List[Dict[str, Any]]:
        cursor = self.db[settings.mongo_tweet_collection].find(
            self._due_query(now),
            {"_id": 1, "id": 1, "is_deleted": 1, "inserted_at": 1, "deletion_check": 1},
        ).sort([("deletion_check.next_at", 1), ("_id", 1)]).limit(BATCH_SIZE)
        return await cursor.to_list(length=BATCH_SIZE)

    async def _refresh_backlog(self, now: datetime):
        if time.monotonic() - self._backlog_at < BACKLOG_REFRESH_SECONDS:
            return
        self._backlog_at = time.monotonic()
        try:
            self.due_backlog = await self.db[settings.mongo_tweet_collection].count_documents(self._due_query(now))
        except Exception:
            logger.warning("Could not count deletion-check backlog", exc_info=True)

    def _pause(self, seconds: float, reason: str):
        self.paused_until = max(self.paused_until, time.monotonic() + seconds)
        self.pause_reason = reason
        logger.warning("Tweet deletion checker paused for %ss: %s", int(seconds), reason)
        _record_event("TweetDeletionCheckerPause", {"seconds": int(seconds), "reason": reason})

    async def process_tweet(self, doc: Dict[str, Any]) -> Optional[str]:
        """Check one tweet and persist the result with a single update. Returns the transition."""
        tweet_id = doc["id"]
        result = await self._check_tweet(tweet_id)
        self.stats["last_check_time"] = datetime.now(timezone.utc).isoformat()

        if result["status"] == "rate_limited":
            self.stats["total_rate_limited"] += 1
            self._pause(result["retry_after"], "HTTP 429")
            return None

        self.stats["total_checked"] += 1
        if result["status"] == "error":
            self.stats["total_errors"] += 1
            logger.info(f"Session ID: 0 -- Error checking tweet {tweet_id}: {result['error']}")
            if result.get("transient"):
                self.consecutive_failures += 1
                if self.consecutive_failures >= OUTAGE_THRESHOLD:
                    exponent = self.consecutive_failures - OUTAGE_THRESHOLD
                    self._pause(min(60 * 2 ** exponent, OUTAGE_MAX_PAUSE_SECONDS), result["error"])
        else:
            self.consecutive_failures = 0

        now = datetime.now(timezone.utc)
        visible = result["status"] == "active" and await self._has_active_annotation(tweet_id)
        update, transition = self._plan_update(doc, result, now, visible)
        await self.db[settings.mongo_tweet_collection].update_one({"_id": doc["_id"]}, update)

        if transition == "deleted":
            self.stats["total_deleted"] += 1
            self.stats["last_deleted_tweet_id"] = tweet_id
            logger.info(f"Session ID: 0 -- Marked tweet {tweet_id} as deleted. Reason: {result.get('reason')}")
        elif transition == "revived":
            self.stats["total_revived"] += 1
            logger.info(f"Session ID: 0 -- Marked tweet {tweet_id} as not deleted")
        elif transition == "candidate":
            self.stats["total_candidates"] += 1
        if transition:
            _record_event("TweetDeletionTransition", {
                "tweet_id": tweet_id, "transition": transition, "reason": result.get("reason"),
            })
        return transition

    # ------------------------------------------------------------------ lease

    def _lease_collection(self):
        return self.db["_worker_leases"]

    async def _acquire_lease(self) -> bool:
        now = datetime.now(timezone.utc)
        try:
            lease = await self._lease_collection().find_one_and_update(
                {"_id": LEASE_KEY, "$or": [{"expires_at": {"$lte": now}}, {"owner": self.owner}]},
                {"$set": {"owner": self.owner, "expires_at": now + LEASE_TTL}},
                upsert=True, return_document=ReturnDocument.AFTER,
            )
        except DuplicateKeyError:
            return False
        if lease is None:
            return False
        self._last_renew = time.monotonic()
        return True

    async def _renew_if_due(self) -> bool:
        if time.monotonic() - self._last_renew < LEASE_RENEW_SECONDS:
            return True
        return await self._acquire_lease()

    async def _release_lease(self):
        if self.db is not None:
            await self._lease_collection().delete_one({"_id": LEASE_KEY, "owner": self.owner})

    # ------------------------------------------------------------------ loop

    async def _check_loop(self):
        logger.info(f"Session ID: 0 -- Starting tweet deletion check loop (interval: {self.check_interval}s)")
        while self.running:
            try:
                if not await self._acquire_lease():
                    self.role = "standby"
                    await asyncio.sleep(IDLE_SLEEP_SECONDS)
                    continue
                self.role = "active"
                remaining = self.paused_until - time.monotonic()
                if remaining > 0:
                    await asyncio.sleep(min(remaining, IDLE_SLEEP_SECONDS))
                    continue
                self.pause_reason = None
                now = datetime.now(timezone.utc)
                await self._refresh_backlog(now)
                docs = await self._due_batch(now)
                if not docs:
                    self.due_backlog = 0
                    await asyncio.sleep(IDLE_SLEEP_SECONDS)
                    continue
                for doc in docs:
                    if not self.running or self.paused_until > time.monotonic():
                        break
                    await self.process_tweet(doc)
                    if not await self._renew_if_due():
                        self.role = "standby"
                        break
                    await asyncio.sleep(self.check_interval)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.error(f"Session ID: 0 -- Error in tweet deletion check loop: {exc}")
                await asyncio.sleep(self.check_interval)
        logger.info("Session ID: 0 -- Tweet deletion check loop stopped")

    async def start_check_task(self):
        if not self.enabled:
            logger.warning("Session ID: 0 -- Tweet deletion checker not enabled")
            return
        if self.check_task and not self.check_task.done():
            logger.warning("Session ID: 0 -- Tweet deletion check task already running")
            return
        self.running = True
        self.check_task = asyncio.create_task(self._check_loop())
        logger.info("Session ID: 0 -- Tweet deletion check task started")

    async def stop_check_task(self):
        self.running = False
        if self.check_task and not self.check_task.done():
            logger.info("Session ID: 0 -- Stopping tweet deletion check task...")
            self.check_task.cancel()
            try:
                await self.check_task
            except asyncio.CancelledError:
                pass
        try:
            await self._release_lease()
        except Exception:
            logger.warning("Could not release tweet deletion checker lease", exc_info=True)
        logger.info("Session ID: 0 -- Tweet deletion check task stopped")

    async def close(self):
        if self._session:
            await self._session.close()
            self._session = None
            logger.info("Session ID: 0 -- Tweet deletion checker HTTP session closed")

    def get_stats(self) -> Dict[str, Any]:
        return {
            **self.stats,
            "enabled": self.enabled,
            "running": self.running,
            "role": self.role,
            "check_interval": self.check_interval,
            "due_backlog": self.due_backlog,
            "paused_for_seconds": max(0, int(self.paused_until - time.monotonic())),
            "pause_reason": self.pause_reason,
        }


tweet_deletion_checker = TweetDeletionChecker()


async def get_tweet_deletion_checker() -> TweetDeletionChecker:
    return tweet_deletion_checker
