"""API helpers without a server: SSE parsing (client), the rate limiter, the secret check."""

from __future__ import annotations

import secrets

import pytest

from support_agent.api.client import parse_sse
from support_agent.api.security import RateLimiter
from support_agent.auth import InsecureSecretError, require_private_jwt_secret
from support_agent.config import DEV_JWT_SECRET, EXAMPLE_JWT_SECRET, Settings


@pytest.mark.parametrize("public", [DEV_JWT_SECRET, EXAMPLE_JWT_SECRET])
def test_published_jwt_secrets_are_refused(public: str) -> None:
    with pytest.raises(InsecureSecretError, match="JWT_SECRET"):
        require_private_jwt_secret(Settings(_env_file=None, jwt_secret=public))  # type: ignore[call-arg]


def test_a_random_jwt_secret_is_accepted() -> None:
    own = secrets.token_urlsafe(48)
    require_private_jwt_secret(Settings(_env_file=None, jwt_secret=own))  # type: ignore[call-arg]


def test_parse_sse_reads_events_and_skips_pings() -> None:
    lines = [
        ": ping",
        "",
        "event: progress",
        'data: {"node": "classifier", "label": "Understanding"}',
        "",
        "event: result",
        'data: {"outcome": "resolved"}',
    ]
    assert list(parse_sse(lines)) == [
        ("progress", {"node": "classifier", "label": "Understanding"}),
        ("result", {"outcome": "resolved"}),
    ]


def test_rate_limiter_uses_a_sliding_window_per_key() -> None:
    limiter = RateLimiter(per_minute=2)
    assert limiter.check("a", now=0.0) is None
    assert limiter.check("a", now=10.0) is None
    wait = limiter.check("a", now=20.0)
    assert wait == 40.0  # the first hit leaves the window at t=60
    assert limiter.check("b", now=20.0) is None  # other customers are not affected
    assert limiter.check("a", now=60.0) is None
