"""Token-free video metadata: FxTwitter first, Twitter syndication second."""
import asyncio
import logging
import math
from datetime import datetime
from typing import Any, Dict
from urllib.parse import urlsplit
from uuid import uuid4

import aiohttp

from app.annotations.fields import validate_tweet_id, valid_x_username
from app.annotations.resolver import TweetResolutionError

logger = logging.getLogger(__name__)
FX_URL = "https://api.fxtwitter.com/i/status/"
SYNDICATION_URL = "https://cdn.syndication.twimg.com/tweet-result"


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def _mp4(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    try:
        url = urlsplit(value)
    except ValueError:
        return False
    return url.scheme == "https" and url.netloc == "video.twimg.com" and url.path.endswith(".mp4")


def _video_url(video: Dict[str, Any]) -> str:
    raw_variants = video.get("variants")
    variants = [
        item for item in (raw_variants if isinstance(raw_variants, list) else [])
        if isinstance(item, dict) and item.get("content_type") == "video/mp4" and _mp4(item.get("url"))
    ]
    if variants:
        return max(variants, key=lambda item: item.get("bitrate") if _number(item.get("bitrate")) else 0)["url"]
    if _mp4(video.get("url")):
        return video["url"]
    raise TweetResolutionError(422, "Tweet video has no valid downloadable MP4")


def parse_metadata(tweet_id: str, payload: Any, provider: str) -> Dict[str, Any]:
    if not isinstance(payload, dict):
        raise TweetResolutionError(503, "Video metadata response is invalid")
    if provider == "fxtwitter":
        tweet = payload.get("tweet")
        if not isinstance(tweet, dict) or str(tweet.get("id")) != tweet_id:
            raise TweetResolutionError(404, "Tweet was not found or is unavailable")
        media = tweet.get("media") or {}
        videos = media.get("videos", []) if isinstance(media, dict) else []
        video = next((item for item in (videos if isinstance(videos, list) else []) if isinstance(item, dict)), None)
        if video is None:
            raise TweetResolutionError(422, "Tweet does not contain a video")
        duration = video.get("duration")
        timestamp = tweet.get("created_timestamp")
        views = tweet.get("views")
    else:
        tweet = payload
        if tweet.get("id_str") != tweet_id:
            raise TweetResolutionError(404, "Tweet was not found or is unavailable")
        details = tweet.get("mediaDetails")
        video = next((item for item in (details if isinstance(details, list) else [])
                      if isinstance(item, dict) and item.get("type") in ("video", "animated_gif")), None)
        if video is None:
            raise TweetResolutionError(422, "Tweet does not contain a video")
        video = video.get("video_info") or {}
        if not isinstance(video, dict):
            raise TweetResolutionError(503, "Video metadata response is invalid")
        millis = video.get("duration_millis")
        duration = millis / 1000 if _number(millis) else None
        try:
            timestamp = int(datetime.fromisoformat(tweet["created_at"].replace("Z", "+00:00")).timestamp())
        except (KeyError, ValueError, TypeError, AttributeError):
            raise TweetResolutionError(503, "Video metadata has no valid creation timestamp") from None
        # Syndication viewCount is often zero/a placeholder, not the tweet's real views.
        views = None
    if not _number(duration) or not _number(timestamp) or timestamp <= 0:
        raise TweetResolutionError(503, "Video metadata is missing duration or creation timestamp")
    author = tweet.get("author" if provider == "fxtwitter" else "user")
    username = valid_x_username(author.get("screen_name")) if isinstance(author, dict) else None
    return {
        "id": tweet_id, "download_link": _video_url(video), "media_duration": round(duration, 3),
        "timestamp": int(timestamp), "views": views if _number(views) else None,
        "sensitive": tweet.get("possibly_sensitive") if isinstance(tweet.get("possibly_sensitive"), bool) else None,
        "author_username": username,
    }


class PublicTweetResolver:
    def __init__(self, timeout_seconds: float = 10.0):
        self.timeout_seconds = timeout_seconds

    async def _request(self, provider: str, tweet_id: str):
        url = FX_URL + tweet_id if provider == "fxtwitter" else SYNDICATION_URL
        params = None if provider == "fxtwitter" else {"id": tweet_id, "lang": "en", "token": uuid4().hex}
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=self.timeout_seconds)) as session:
            async with session.get(
                url, params=params, headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"},
                allow_redirects=False,
            ) as response:
                if response.status != 200:
                    code = 404 if response.status in (403, 404) else 503
                    raise TweetResolutionError(code, f"Video metadata provider returned HTTP {response.status}")
                try:
                    return await response.json()
                except (ValueError, aiohttp.ContentTypeError):
                    raise TweetResolutionError(503, "Video metadata provider returned invalid JSON") from None

    async def resolve(self, tweet_id: str) -> Dict[str, Any]:
        validate_tweet_id(tweet_id)
        failures = []
        for provider in ("fxtwitter", "syndication"):
            try:
                payload = await self._request(provider, tweet_id)
                result = parse_metadata(tweet_id, payload, provider)
                logger.info("Video metadata resolved provider=%s tweet_id=%s", provider, tweet_id)
                return result
            except (asyncio.TimeoutError, aiohttp.ClientError) as exc:
                failure = TweetResolutionError(503, "Video metadata provider is temporarily unreachable")
                logger.warning("Video metadata failed provider=%s tweet_id=%s error=%s", provider, tweet_id, type(exc).__name__)
                failures.append(failure)
            except TweetResolutionError as exc:
                logger.warning("Video metadata failed provider=%s tweet_id=%s status=%s", provider, tweet_id, exc.status_code)
                failures.append(exc)
        if any(failure.status_code == 503 for failure in failures):
            raise TweetResolutionError(503, "Video metadata could not be retrieved; draft preserved, retry later")
        raise failures[-1]
