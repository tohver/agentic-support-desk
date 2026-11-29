"""Identity from the bearer token only, and a per-customer rate limit."""

from __future__ import annotations

import time
from collections import deque
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from support_agent.auth import AuthError, Identity, verify_token

bearer = HTTPBearer(auto_error=False, description="JWT issued by the channel adapter")


def current_identity(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
) -> Identity:
    """The customer and tenant come from the verified token, never from the request body."""
    if credentials is None:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "missing bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    try:
        return verify_token(credentials.credentials, request.app.state.services.settings)
    except AuthError as exc:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "invalid token",
            headers={"WWW-Authenticate": 'Bearer error="invalid_token"'},
        ) from exc


class RateLimiter:
    """Sliding window per key, in process memory.

    One API process holds all counters; several workers would need a shared store (Redis or a
    table), which is noted in DECISIONS.md.
    """

    def __init__(self, per_minute: int, window_s: float = 60.0) -> None:
        self.per_minute = per_minute
        self.window_s = window_s
        self._hits: dict[str, deque[float]] = {}

    def check(self, key: str, now: float | None = None) -> float | None:
        """None if allowed (and counted), else seconds until the next request is allowed."""
        now = time.monotonic() if now is None else now
        hits = self._hits.setdefault(key, deque())
        while hits and now - hits[0] >= self.window_s:
            hits.popleft()
        if len(hits) >= self.per_minute:
            return max(0.0, self.window_s - (now - hits[0]))
        hits.append(now)
        return None


def rate_limited(
    request: Request, identity: Annotated[Identity, Depends(current_identity)]
) -> Identity:
    """Dependency for the endpoints that cost model calls or change data."""
    services = request.app.state.services
    wait = services.limiter.check(f"{identity.tenant_id}:{identity.customer_id}")
    if wait is not None:
        services.metrics.rate_limited.inc()
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            "too many requests",
            headers={"Retry-After": str(int(wait) + 1)},
        )
    return identity


Customer = Annotated[Identity, Depends(current_identity)]
LimitedCustomer = Annotated[Identity, Depends(rate_limited)]
