"""Per-account sliding-window rate limits for annotation actions (in-memory, per process)."""
import logging
import math
import time
from collections import defaultdict, deque
from typing import Callable, Deque, Dict, Tuple

from fastapi import HTTPException, status

logger = logging.getLogger(__name__)


class AccountRateLimiter:
    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self._clock = clock
        self._events: Dict[Tuple[str, str], Deque[float]] = defaultdict(deque)

    def check(self, action: str, uid: str, limit: int, window_seconds: int) -> None:
        now = self._clock()
        events = self._events[(action, uid)]
        while events and now - events[0] >= window_seconds:
            events.popleft()
        if len(events) >= limit:
            retry_after = max(1, math.ceil(window_seconds - (now - events[0])))
            logger.warning("Annotation rate limit exceeded action=%s uid=%s limit=%s/%ss", action, uid, limit, window_seconds)
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Too many {action} requests; retry in {retry_after} seconds",
                headers={"Retry-After": str(retry_after)},
            )
        events.append(now)

    def reset(self) -> None:
        self._events.clear()


annotation_rate_limiter = AccountRateLimiter()