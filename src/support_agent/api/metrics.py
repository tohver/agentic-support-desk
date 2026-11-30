"""Prometheus metrics of the API (one registry per app, so tests do not share counters).

Turn metrics come from `TurnTracer` (node latency, model calls, tokens, cost); cache hit rates
are read from the caches themselves at scrape time.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

from prometheus_client import CollectorRegistry, Counter, Histogram
from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily
from prometheus_client.registry import Collector

from support_agent.observability.tracing import TurnTrace

LATENCY_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 2, 3, 4, 6, 8, 12, 20, 40)
COST_BUCKETS = (0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1)

# name -> (hits, misses), read at scrape time
CacheStats = Callable[[], dict[str, tuple[int, int]]]


class _CacheCollector(Collector):
    def __init__(self) -> None:
        self.sources: list[CacheStats] = []

    def collect(self) -> Iterator[CounterMetricFamily | GaugeMetricFamily]:
        stats: dict[str, tuple[int, int]] = {}
        for source in self.sources:
            stats |= source()
        hits = CounterMetricFamily("support_cache_hits", "Cache hits", labels=["cache"])
        misses = CounterMetricFamily("support_cache_misses", "Cache misses", labels=["cache"])
        rate = GaugeMetricFamily("support_cache_hit_ratio", "Hits / lookups", labels=["cache"])
        for name, (h, m) in sorted(stats.items()):
            hits.add_metric([name], h)
            misses.add_metric([name], m)
            rate.add_metric([name], h / (h + m) if h + m else 0.0)
        yield hits
        yield misses
        yield rate

    def describe(self) -> Iterator[CounterMetricFamily | GaugeMetricFamily]:
        return iter(())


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
            buckets=LATENCY_BUCKETS,
        )
        self.first_event_seconds = Histogram(
            "support_first_event_seconds",
            "Time to the first progress event shown to the customer",
            registry=r,
            buckets=LATENCY_BUCKETS,
        )
        self.node_seconds = Histogram(
            "support_node_seconds",
            "Graph node latency",
            ["node"],
            registry=r,
            buckets=LATENCY_BUCKETS,
        )
        self.llm_seconds = Histogram(
            "support_llm_seconds",
            "Model call latency",
            ["model"],
            registry=r,
            buckets=LATENCY_BUCKETS,
        )
        self.llm_tokens = Counter(
            "support_llm_tokens_total",
            "Model tokens (input_uncached, cache_read, cache_write, output)",
            ["model", "kind"],
            registry=r,
        )
        self.llm_cost = Counter(
            "support_llm_cost_usd_total", "Model cost at list prices", ["model"], registry=r
        )
        self.turn_cost = Histogram(
            "support_turn_cost_usd",
            "Model cost of one message at list prices, by route",
            ["handled_by"],
            registry=r,
            buckets=COST_BUCKETS,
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
        self._caches = _CacheCollector()
        r.register(self._caches)

    def add_cache_source(self, source: CacheStats) -> None:
        self._caches.sources.append(source)

    def observe_trace(self, trace: TurnTrace, route: str | None) -> None:
        for node, seconds in trace.node_seconds().items():
            self.node_seconds.labels(node).observe(seconds)
        for call in trace.llm_calls:
            u = call.usage
            self.llm_seconds.labels(call.model).observe(call.seconds)
            for kind, n in (
                ("input_uncached", u.uncached_input),
                ("cache_read", u.cache_read),
                ("cache_write", u.cache_write),
                ("output", u.output),
            ):
                if n:
                    self.llm_tokens.labels(call.model, kind).inc(n)
            if call.cost_usd:
                self.llm_cost.labels(call.model).inc(call.cost_usd)
        cost = trace.cost_usd
        if route is not None and cost is not None:
            self.turn_cost.labels(route).observe(cost)
