"""Prometheus metrics of the API (one registry per app, so tests do not share counters)."""

from __future__ import annotations

from dataclasses import dataclass, field

from prometheus_client import CollectorRegistry, Counter, Histogram


@dataclass
class Metrics:
    registry: CollectorRegistry = field(default_factory=CollectorRegistry)

    def __post_init__(self) -> None:
        r = self.registry
        self.messages = Counter(
            "support_messages_total",
            "Customer messages by route and outcome",
            ["handled_by", "outcome"],
            registry=r,
        )
        self.turn_seconds = Histogram(
            "support_turn_seconds",
            "Time to the final result of a message, by route",
            ["handled_by"],
            registry=r,
            buckets=(0.25, 0.5, 1, 2, 3, 4, 6, 8, 12, 20, 40),
        )
        self.escalations = Counter(
            "support_escalations_total", "Escalated turns by team", ["team"], registry=r
        )
        self.confirmations = Counter(
            "support_confirmations_total", "Answered confirmations", ["decision"], registry=r
        )
        self.rate_limited = Counter(
            "support_rate_limited_total", "Requests rejected by the rate limit", registry=r
        )
