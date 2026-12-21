import logging
import os
import sys
from pathlib import Path

import pytest
from fastapi import HTTPException, status
from starlette.requests import Request

# Ensure project root is on sys.path so "app" package imports succeed during tests
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Ensure required settings environment variables exist before importing the app config
# os.environ.setdefault("ATLAS_USERNAME", "test_user")
# os.environ.setdefault("ATLAS_PASSWORD", "test_pass")
# os.environ.setdefault("ATLAS_DATABASE", "test_db")
# os.environ.setdefault("ATLAS_CLUSTER_ADDRESS", "test.cluster.mongodb.net")

from app.rate_limiting import (
    check_rate_limit,
    rate_limit_service,
    rate_limit_storage,
    settings,
)


def _build_request(session_id: str) -> Request:
    """Create a minimal ASGI request with a custom X-Session-Id header"""
    scope = {
        "type": "http",
        "method": "GET",
        "path": "/test",
        "headers": [(b"x-session-id", session_id.encode("ascii"))],
        "client": ("testclient", 12345),
        "query_string": b"",
    }
    return Request(scope)


def test_check_rate_limit_blocks_requests_after_limit(monkeypatch):
    log = logging.getLogger("tests.rate_limiting")

    async def _run():
        # Ensure a clean slate for the in-memory store
        rate_limit_storage.clear()
        rate_limit_service.storage.clear()

        # Configure a small limit for the test scenario
        monkeypatch.setattr(settings, "rate_limit_calls", 2)
        monkeypatch.setattr(settings, "rate_limit_period", 60)
        log.info(
            "Configured rate limit for test: limit=%s window=%ss",
            settings.rate_limit_calls,
            settings.rate_limit_period,
        )

        request = _build_request("session-123")
        log.info("Executing rate limit test for session_id=%s", "session-123")

        # First two calls should pass without raising an exception
        await check_rate_limit(request)
        await check_rate_limit(request)
        log.info("First two requests completed successfully")

        # The third call should trigger the rate limit
        with pytest.raises(HTTPException) as exc_info:
            await check_rate_limit(_build_request("rotated-crawler-session"))
        log.info(
            "Third request raised HTTPException as expected: status=%s exceeded=True",
            exc_info.value.status_code,
        )

        assert exc_info.value.status_code == status.HTTP_429_TOO_MANY_REQUESTS
        assert exc_info.value.detail["error"] == "Rate limit exceeded"

    import anyio

    anyio.run(_run)


def _identifier_seen(peer: str, forwarded_for: str | None, trusted: str) -> str:
    """Run get_client_identifier behind uvicorn's ProxyHeadersMiddleware, as run.py configures it."""
    import anyio
    from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

    from app.rate_limiting import get_client_identifier

    seen = {}

    async def endpoint(scope, receive, send):
        seen["id"] = await get_client_identifier(Request(scope))

    headers = [(b"x-forwarded-for", forwarded_for.encode())] if forwarded_for else []
    scope = {"type": "http", "method": "GET", "path": "/", "headers": headers,
             "client": (peer, 5000), "query_string": b""}
    anyio.run(ProxyHeadersMiddleware(endpoint, trusted_hosts=trusted), scope, None, None)
    return seen["id"]


def test_forwarded_for_used_only_from_trusted_peer():
    # SSR traffic from the trusted web server is keyed per visitor, not per server
    assert _identifier_seen("127.0.0.1", "203.0.113.7", "127.0.0.1") == "ip:203.0.113.7"
    assert _identifier_seen("127.0.0.1", "203.0.113.8", "127.0.0.1") == "ip:203.0.113.8"
    # Untrusted callers cannot choose their own bucket by spoofing the header
    assert _identifier_seen("198.51.100.4", "203.0.113.7", "127.0.0.1") == "ip:198.51.100.4"
    # A spoofed left-most hop is ignored; the right-most untrusted hop wins
    assert _identifier_seen("10.0.0.5", "1.1.1.1, 203.0.113.9", "10.0.0.0/8") == "ip:203.0.113.9"
    # No header: fall back to the peer address
    assert _identifier_seen("127.0.0.1", None, "127.0.0.1") == "ip:127.0.0.1"


def test_authenticated_visitors_have_separate_quotas_and_forgery_is_ignored(monkeypatch):
    import anyio
    import hashlib
    import hmac
    from pydantic import SecretStr
    from app.rate_limiting import get_client_identifier

    secret = "offline-test-visitor-secret-32-chars"
    monkeypatch.setattr(settings, "visitor_identity_secret", SecretStr(secret))
    monkeypatch.setattr(settings, "rate_limit_calls", 1)
    monkeypatch.setattr("app.rate_limiting.time.time", lambda: 1700000000.5)
    rate_limit_storage.clear()

    def request(address, timestamp="1700000000", valid=True):
        signature = hmac.new(secret.encode(), f"v1\n{address}\n{timestamp}".encode(), hashlib.sha256).hexdigest()
        return Request({
            "type": "http", "method": "GET", "path": "/", "client": ("198.51.100.10", 80),
            "headers": [(b"x-tepki-visitor-ip", address.encode()),
                        (b"x-tepki-visitor-timestamp", timestamp.encode()),
                        (b"x-tepki-visitor-signature", (signature if valid else "0" * 64).encode())],
            "query_string": b"",
        })

    async def run():
        assert await get_client_identifier(request("2001:0db8::1")) == "ip:2001:db8::1"
        for address in ("203.0.113.1", "203.0.113.2"):
            assert await check_rate_limit(request(address)) == f"ip:{address}"
            with pytest.raises(HTTPException) as error:
                await check_rate_limit(request(address))
            assert error.value.status_code == 429
            assert int(error.value.headers["Retry-After"]) > 0
        for forged in (request("203.0.113.3", valid=False),
                       request("203.0.113.3", "1699999900"),
                       request("203.0.113.3", "1700000100"),
                       request("not-an-ip"), request("fe80::1%eth0")):
            assert await get_client_identifier(forged) == "ip:198.51.100.10"

    anyio.run(run)


def test_limiter_reclaims_inactive_visitors_at_window_boundary(monkeypatch):
    import anyio
    from app.rate_limiting import SimpleRateLimitService

    rate_limit_storage.clear()
    limiter = SimpleRateLimitService()
    now = [1700000000.0]
    monkeypatch.setattr("app.rate_limiting.time.time", lambda: now[0])

    async def run():
        assert not await limiter.is_rate_limited("old", limit=1, window=60)
        now[0] += 60
        assert not await limiter.is_rate_limited("new", limit=1, window=60)
        assert "old" not in limiter.storage
        assert not await limiter.is_rate_limited("old", limit=1, window=60)

    anyio.run(run)
