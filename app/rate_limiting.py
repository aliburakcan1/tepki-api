from fastapi import Request, HTTPException, status
from typing import Optional, Dict
from app.config import settings
import logging
import time
import hashlib
import hmac
import ipaddress
import math
import re
from collections import defaultdict

logger = logging.getLogger(__name__)

# In-memory storage for rate limiting
rate_limit_storage: Dict[str, Dict] = defaultdict(dict)


def get_session_id(request: Request) -> Optional[str]:
    """Extract session ID from X-Session-Id header"""
    return request.headers.get("X-Session-Id")


def get_remote_address(request: Request) -> str:
    """Get remote address from request"""
    return request.client.host if request.client else "127.0.0.1"


async def get_client_identifier(request: Request) -> str:
    """Accept visitor addresses only when authenticated by the web server."""
    secret = settings.visitor_identity_secret
    address = request.headers.get("X-Tepki-Visitor-IP", "")
    timestamp = request.headers.get("X-Tepki-Visitor-Timestamp", "")
    signature = request.headers.get("X-Tepki-Visitor-Signature", "")
    if secret is not None and (address or timestamp or signature):
        valid = bool(re.fullmatch(r"[0-9]{1,12}", timestamp)
                     and re.fullmatch(r"[a-f0-9]{64}", signature)
                     and abs(time.time() - int(timestamp)) <= 60)
        if valid:
            try:
                parsed = ipaddress.ip_address(address)
            except ValueError:
                valid = False
            else:
                expected = hmac.new(
                    secret.get_secret_value().encode(),
                    f"v1\n{address}\n{timestamp}".encode(),
                    hashlib.sha256,
                ).hexdigest()
                if "%" not in address and hmac.compare_digest(signature, expected):
                    return f"ip:{parsed.compressed}"
        logger.warning("Rejected unauthenticated or expired visitor identity")
    return f"ip:{get_remote_address(request)}"


class SimpleRateLimitService:
    """Simple in-memory rate limiting service"""
    
    def __init__(self):
        self.storage = rate_limit_storage
        self._last_sweep = 0.0
        logger.info("Session ID: 0 -- Simple rate limiting service initialized (no Redis)")

    def _clean_expired_entries(self, identifier: str, current_time: float, window: int):
        """Clean expired entries for a client"""
        if identifier in self.storage:
            client_data = self.storage[identifier]
            # Remove entries older than the window
            expired_keys = []
            for timestamp in client_data.get('requests', []):
                if current_time - timestamp >= window:
                    expired_keys.append(timestamp)
            
            for key in expired_keys:
                if key in client_data.get('requests', []):
                    client_data['requests'].remove(key)

    async def is_rate_limited(self, identifier: str, limit: int = None, window: int = None) -> bool:
        """Check if client is rate limited"""
        limit = settings.rate_limit_calls if limit is None else limit
        window = settings.rate_limit_period if window is None else window
        if limit < 1 or window < 1:
            raise ValueError("Rate limit and window must be positive")
        current_time = time.time()
        if current_time - self._last_sweep >= window:
            for key in list(self.storage):
                self._clean_expired_entries(key, current_time, window)
                if not self.storage[key].get("requests"):
                    del self.storage[key]
            self._last_sweep = current_time
        self._clean_expired_entries(identifier, current_time, window)
        client_data = self.storage.setdefault(identifier, {"requests": []})
        if len(client_data["requests"]) >= limit:
            logger.warning("Rate limit exceeded %s requests in %ss", limit, window)
            return True
        client_data["requests"].append(current_time)
        return False

    async def get_rate_limit_info(self, identifier: str) -> dict:
        """Get rate limit information for a client"""
        limit = settings.rate_limit_calls
        window = settings.rate_limit_period
        current_time = time.time()
        self._clean_expired_entries(identifier, current_time, window)
        requests = self.storage.get(identifier, {}).get("requests", [])
        reset = max(0, window - (current_time - min(requests))) if requests else 0
        return {
            "limit": limit,
            "remaining": max(0, limit - len(requests)),
            "reset": math.ceil(reset),
        }

    async def reset_rate_limit(self, identifier: str):
        """Reset rate limit for a client (admin function)"""
        self.storage.pop(identifier, None)


rate_limit_service = SimpleRateLimitService()


async def check_rate_limit(request: Request):
    """Dependency to check rate limits"""
    identifier = await get_client_identifier(request)
    
    if await rate_limit_service.is_rate_limited(identifier):
        rate_info = await rate_limit_service.get_rate_limit_info(identifier)
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            headers={"Retry-After": str(rate_info["reset"])},
            detail={
                "error": "Rate limit exceeded",
                "limit": rate_info["limit"],
                "remaining": rate_info["remaining"],
                "reset": rate_info["reset"]
            }
        )
    
    return identifier
