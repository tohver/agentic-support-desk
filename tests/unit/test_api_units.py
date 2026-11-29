"""API helpers without a server: SSE parsing (client) and the rate limiter."""

from __future__ import annotations

from support_agent.api.client import parse_sse
from support_agent.api.security import RateLimiter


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
