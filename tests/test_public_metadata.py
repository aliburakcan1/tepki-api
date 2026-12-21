import asyncio
from unittest.mock import AsyncMock

import aiohttp
import pytest

from app.annotations.public_metadata import PublicTweetResolver, parse_metadata
from app.annotations.resolver import TweetResolutionError

ID = "1900000000000000001"
URL = "https://video.twimg.com/video.mp4"


def fx():
    return {"tweet": {"id": ID, "created_timestamp": 1751877489, "views": 20,
                      "possibly_sensitive": False,
                      "media": {"videos": [{"url": URL, "duration": 60.128}]}}}


def syndication():
    return {"id_str": ID, "created_at": "2025-07-07T08:38:09.000Z",
            "possibly_sensitive": False, "mediaDetails": [
                {"type": "video", "video_info": {"duration_millis": 60128, "variants": [
                    {"content_type": "video/mp4", "bitrate": 10, "url": URL},
                    {"content_type": "video/mp4", "bitrate": 20, "url": "https://video.twimg.com/best.mp4"},
                ]}}]}


def test_fx_is_first_and_fallback_not_called_on_success():
    resolver = PublicTweetResolver()
    resolver._request = AsyncMock(return_value=fx())
    result = asyncio.run(resolver.resolve(ID))
    assert result["media_duration"] == 60.128 and result["download_link"] == URL
    resolver._request.assert_awaited_once_with("fxtwitter", ID)


@pytest.mark.parametrize("failure", [
    asyncio.TimeoutError(), aiohttp.ClientConnectionError(),
    TweetResolutionError(503, "HTTP 429"), TweetResolutionError(404, "not found"),
    {}, {"tweet": {"id": "wrong"}}, {"tweet": {"id": ID, "media": {}}},
])
def test_falls_back_on_provider_or_payload_failure(failure):
    resolver = PublicTweetResolver()
    resolver._request = AsyncMock(side_effect=[failure, syndication()])
    result = asyncio.run(resolver.resolve(ID))
    assert [call.args[0] for call in resolver._request.await_args_list] == ["fxtwitter", "syndication"]
    assert result["media_duration"] == 60.128
    assert result["download_link"] == "https://video.twimg.com/best.mp4"
    assert result["timestamp"] == 1751877489 and result["views"] is None


def test_both_providers_failing_returns_explicit_error():
    resolver = PublicTweetResolver()
    resolver._request = AsyncMock(side_effect=TweetResolutionError(503, "unavailable"))
    with pytest.raises(TweetResolutionError) as exc:
        asyncio.run(resolver.resolve(ID))
    assert exc.value.status_code == 503 and "draft preserved" in exc.value.detail


@pytest.mark.parametrize("url", ["http://video.twimg.com/a.mp4", "https://evil.test/a.mp4",
                                 "https://video.twimg.com.evil.test/a.mp4", "https://video.twimg.com/a.m3u8"])
def test_rejects_non_twitter_mp4(url):
    payload = fx()
    payload["tweet"]["media"]["videos"][0]["url"] = url
    with pytest.raises(TweetResolutionError):
        parse_metadata(ID, payload, "fxtwitter")


def test_invalid_id_never_reaches_network():
    resolver = PublicTweetResolver()
    resolver._request = AsyncMock()
    with pytest.raises(ValueError):
        asyncio.run(resolver.resolve("https://evil.test"))
    resolver._request.assert_not_awaited()
