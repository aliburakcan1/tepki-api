"""Resolve metadata for tweets that are not yet in the catalog.

Only the official X API v2 is used, addressed by a validated numeric tweet ID.
User-supplied URLs are never fetched.
"""
import asyncio
import logging
from datetime import datetime
from typing import Any, Dict, Optional

import aiohttp

logger = logging.getLogger(__name__)

X_API_TWEET_URL = "https://api.x.com/2/tweets/{tweet_id}"
X_API_PARAMS = {
    "expansions": "attachments.media_keys",
    "tweet.fields": "created_at,possibly_sensitive,attachments",
    "media.fields": "type,duration_ms,variants,public_metrics",
}


class TweetResolutionError(Exception):
    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


class ResolverNotConfigured(TweetResolutionError):
    def __init__(self):
        super().__init__(
            503,
            "This tweet is not in the catalog and no tweet resolver is configured; "
            "the operator must set X_API_BEARER_TOKEN to add new tweets",
        )


def _parse_timestamp(value: Optional[str]) -> int:
    if not value:
        return 0
    try:
        return int(datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp())
    except ValueError:
        return 0


def extract_video_metadata(tweet_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    """Build catalog tweet metadata from an X API v2 tweet lookup response."""
    data = payload.get("data")
    if not isinstance(data, dict) or str(data.get("id")) != tweet_id:
        errors = payload.get("errors") or []
        titles = {str(error.get("title", "")) for error in errors if isinstance(error, dict)}
        if "Authorization Error" in titles:
            raise TweetResolutionError(404, "Tweet is not publicly accessible (protected or restricted)")
        raise TweetResolutionError(404, "Tweet was not found or has been deleted")

    media_keys = set((data.get("attachments") or {}).get("media_keys") or [])
    media_items = [
        media for media in (payload.get("includes") or {}).get("media") or []
        if isinstance(media, dict) and media.get("media_key") in media_keys
    ]
    videos = [media for media in media_items if media.get("type") in {"video", "animated_gif"}]
    if not videos:
        raise TweetResolutionError(422, "Tweet does not contain a video")

    video = videos[0]
    variants = [
        variant for variant in video.get("variants") or []
        if isinstance(variant, dict)
        and variant.get("content_type") == "video/mp4"
        and isinstance(variant.get("url"), str)
        and variant["url"].startswith("https://video.twimg.com/")
    ]
    if not variants:
        raise TweetResolutionError(422, "Tweet video has no downloadable MP4 variant")
    best = max(variants, key=lambda variant: variant.get("bit_rate") or 0)
    duration_ms = video.get("duration_ms")
    views = (video.get("public_metrics") or {}).get("view_count")
    return {
        "id": tweet_id,
        "timestamp": _parse_timestamp(data.get("created_at")),
        "download_link": best["url"],
        "media_duration": round(duration_ms / 1000, 3) if isinstance(duration_ms, (int, float)) else 0,
        "views": views if isinstance(views, int) else None,
        "sensitive": data.get("possibly_sensitive") is True,
    }


class XApiTweetResolver:
    def __init__(self, bearer_token: Optional[str], timeout_seconds: float = 10.0):
        self.bearer_token = (bearer_token or "").strip() or None
        self.timeout_seconds = timeout_seconds

    @property
    def configured(self) -> bool:
        return self.bearer_token is not None

    async def _request(self, tweet_id: str):
        timeout = aiohttp.ClientTimeout(total=self.timeout_seconds)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.get(
                X_API_TWEET_URL.format(tweet_id=tweet_id),
                params=X_API_PARAMS,
                headers={"Authorization": f"Bearer {self.bearer_token}"},
                allow_redirects=False,
            ) as response:
                body = None
                if response.content_type == "application/json":
                    body = await response.json()
                return response.status, dict(response.headers), body

    async def resolve(self, tweet_id: str) -> Dict[str, Any]:
        if not self.configured:
            logger.error("Tweet resolver unavailable: X_API_BEARER_TOKEN is not configured tweet_id=%s", tweet_id)
            raise ResolverNotConfigured()
        try:
            status, headers, body = await self._request(tweet_id)
        except (asyncio.TimeoutError, aiohttp.ClientError) as exc:
            logger.error("X API request failed tweet_id=%s error=%s", tweet_id, type(exc).__name__)
            raise TweetResolutionError(503, "Tweet resolver is temporarily unreachable; retry later") from exc

        if status == 200 and isinstance(body, dict):
            return extract_video_metadata(tweet_id, body)
        if status in (400, 404):
            raise TweetResolutionError(404, "Tweet was not found or has been deleted")
        if status in (401, 403):
            logger.error("X API rejected the configured bearer token status=%s tweet_id=%s", status, tweet_id)
            raise TweetResolutionError(503, "Tweet resolver credentials were rejected; contact the operator")
        if status == 429:
            reset = headers.get("x-rate-limit-reset") or headers.get("X-Rate-Limit-Reset")
            logger.warning("X API rate limit reached tweet_id=%s reset=%s", tweet_id, reset)
            raise TweetResolutionError(503, "Tweet resolver rate limit reached; retry later")
        logger.error("X API unexpected response status=%s tweet_id=%s", status, tweet_id)
        raise TweetResolutionError(503, f"Tweet resolver returned HTTP {status}; retry later")