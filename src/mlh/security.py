"""Lightweight abuse protection: per-IP rate limiting and request size guards."""

from __future__ import annotations

import threading
import time
from collections import deque

from fastapi import HTTPException, Request

MAX_ASK_BODY_BYTES = 16 * 1024  # 16 KB
MAX_UPLOAD_BODY_BYTES = 6 * 1024 * 1024  # 5 MB file + multipart overhead
MAX_TRACKED_CLIENTS = 2000


def get_client_ip(request: Request) -> str:
    """Return client IP (respecting first X-Forwarded-For entry behind a reverse proxy)."""
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        return forwarded.split(",")[0].strip() or "unknown"
    return request.client.host if request.client else "unknown"


class RateLimiter:
    """Bounded in-memory sliding-window rate limiter per client IP."""

    def __init__(self, max_requests: int, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, key: str) -> None:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            # Keep memory bounded on small free-tier instances.
            if len(self._hits) >= MAX_TRACKED_CLIENTS and key not in self._hits:
                stale = [k for k, dq in self._hits.items() if not dq or dq[-1] < cutoff]
                for k in stale:
                    del self._hits[k]
                if len(self._hits) >= MAX_TRACKED_CLIENTS:
                    oldest = min(self._hits, key=lambda k: self._hits[k][-1] if self._hits[k] else 0.0)
                    del self._hits[oldest]

            dq = self._hits.setdefault(key, deque())
            while dq and dq[0] < cutoff:
                dq.popleft()
            if len(dq) >= self.max_requests:
                raise HTTPException(
                    status_code=429,
                    detail="Too many requests. Please wait a minute and try again.",
                )
            dq.append(now)

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()
