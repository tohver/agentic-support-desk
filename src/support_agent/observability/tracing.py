"""Per-turn tracing: node latency, LLM calls (tokens, prompt cache, cost) and tool calls.

`TurnTracer` is a LangChain callback handler passed in the graph's run config. LangGraph tags
every run inside a node with `metadata["langgraph_node"]`; the node's own run has the node's
name. Model runs carry the `model` label set by the factory (`llm.chat_model`), so each call is
priced per model and profile. The same numbers feed the Prometheus metrics (API), the latency and
cost report (`scripts/benchmark_latency.py`) and the structured turn log.

Langfuse (decision D5) is optional: with `LANGFUSE_PUBLIC_KEY`/`LANGFUSE_SECRET_KEY` set, a
Langfuse handler is added next to the tracer; prompts and outputs pass through the PII mask first.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from functools import cache
from pathlib import Path
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

from support_agent.config import PROJECT_ROOT, Settings
from support_agent.observability.redaction import redact

log = logging.getLogger(__name__)

PRICES_FILE = PROJECT_ROOT / "config" / "prices.json"


# ------------------------------------------------------------------------------ pricing


@dataclass(frozen=True)
class Usage:
    """Token counts of one model call. `input` is the full prompt (cached parts included)."""

    input: int = 0
    output: int = 0
    cache_read: int = 0
    cache_write_5m: int = 0
    cache_write_1h: int = 0

    @property
    def cache_write(self) -> int:
        return self.cache_write_5m + self.cache_write_1h

    @property
    def uncached_input(self) -> int:
        return max(self.input - self.cache_read - self.cache_write, 0)

    @classmethod
    def from_metadata(cls, usage: dict[str, Any] | None) -> Usage:
        """From LangChain `usage_metadata` (OpenAI and Anthropic map to the same keys)."""
        if not usage:
            return cls()
        details = usage.get("input_token_details") or {}
        w5 = int(details.get("ephemeral_5m_input_tokens") or 0)
        w1 = int(details.get("ephemeral_1h_input_tokens") or 0)
        if not (w5 or w1):  # providers without a TTL split report one number (5-minute writes)
            w5 = int(details.get("cache_creation") or 0)
        return cls(
            input=int(usage.get("input_tokens") or 0),
            output=int(usage.get("output_tokens") or 0),
            cache_read=int(details.get("cache_read") or 0),
            cache_write_5m=w5,
            cache_write_1h=w1,
        )


@dataclass(frozen=True)
class Price:
    input: float
    output: float
    cache_read: float
    cache_write_5m: float
    cache_write_1h: float

    def cost(self, u: Usage) -> float:
        per_token = (
            u.uncached_input * self.input
            + u.cache_read * self.cache_read
            + u.cache_write_5m * self.cache_write_5m
            + u.cache_write_1h * self.cache_write_1h
            + u.output * self.output
        )
        return per_token / 1_000_000


@dataclass(frozen=True)
class Pricing:
    prices: dict[str, Price]
    source: str = ""

    def price(self, model: str) -> Price | None:
        """`model` may be a factory label (`anthropic:claude-haiku-5-5`)."""
        return self.prices.get(model.split(":", 1)[-1])

    def cost(self, model: str, usage: Usage) -> float | None:
        price = self.price(model)
        return price.cost(usage) if price else None

    @classmethod
    def load(cls, path: Path = PRICES_FILE) -> Pricing:
        data = json.loads(path.read_text(encoding="utf-8"))
        fields = ("input", "output", "cache_read", "cache_write_5m", "cache_write_1h")
        prices = {
            name: Price(**{k: float(v[k]) for k in fields}) for name, v in data["models"].items()
        }
        return cls(prices, data.get("source", ""))


@cache
def default_pricing() -> Pricing:
    try:
        return Pricing.load()
    except (OSError, KeyError, ValueError) as exc:  # a broken price file must not stop a turn
        log.warning("price table unavailable (%s); costs are reported as n/a", exc)
        return Pricing({})


# ------------------------------------------------------------------------------ records


@dataclass
class NodeSpan:
    node: str
    start: float  # perf_counter seconds
    end: float

    @property
    def seconds(self) -> float:
        return self.end - self.start


@dataclass
class LlmCall:
    node: str | None
    model: str
    start: float
    end: float
    usage: Usage
    cost_usd: float | None
    error: bool = False

    @property
    def seconds(self) -> float:
        return self.end - self.start


@dataclass
class ToolSpan:
    node: str | None
    tool: str
    seconds: float


@dataclass
class TurnTrace:
    """What one turn cost and where its time went."""

    trace_id: str
    nodes: list[NodeSpan] = field(default_factory=list)
    llm_calls: list[LlmCall] = field(default_factory=list)
    tools: list[ToolSpan] = field(default_factory=list)

    @property
    def cost_usd(self) -> float | None:
        """None if any call used a model without a price (the total would be too low)."""
        costs = [c.cost_usd for c in self.llm_calls]
        return None if any(c is None for c in costs) else sum(c for c in costs if c is not None)

    @property
    def tokens(self) -> Usage:
        calls = [c.usage for c in self.llm_calls]
        return Usage(
            input=sum(u.input for u in calls),
            output=sum(u.output for u in calls),
            cache_read=sum(u.cache_read for u in calls),
            cache_write_5m=sum(u.cache_write_5m for u in calls),
            cache_write_1h=sum(u.cache_write_1h for u in calls),
        )

    def node_seconds(self) -> dict[str, float]:
        """Total time per node (a node that runs twice, e.g. account, is summed)."""
        out: dict[str, float] = {}
        for span in self.nodes:
            out[span.node] = out.get(span.node, 0.0) + span.seconds
        return out

    def parallel_saving(self, nodes: list[str]) -> tuple[float, float] | None:
        """(sum of the nodes' durations, wall time from first start to last end) for a fan-out."""
        spans = [s for s in self.nodes if s.node in nodes]
        if len(spans) < 2:
            return None
        return sum(s.seconds for s in spans), max(s.end for s in spans) - min(
            s.start for s in spans
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "cost_usd": self.cost_usd,
            "tokens": asdict(self.tokens),
            "nodes": self.node_seconds(),
            "llm_calls": [
                {
                    "node": c.node,
                    "model": c.model,
                    "seconds": round(c.seconds, 3),
                    "usage": asdict(c.usage),
                    "cost_usd": c.cost_usd,
                    "error": c.error,
                }
                for c in self.llm_calls
            ],
            "tools": [asdict(t) for t in self.tools],
        }


# ------------------------------------------------------------------------------ callback


class TurnTracer(BaseCallbackHandler):
    """Collects a `TurnTrace` from LangChain/LangGraph callbacks (no network, no state)."""

    run_inline = True  # plain bookkeeping: no executor hop for async runs

    def __init__(self, trace_id: str, pricing: Pricing | None = None) -> None:
        self.trace = TurnTrace(trace_id)
        self.pricing = pricing or default_pricing()
        self._nodes: dict[UUID, tuple[str, float]] = {}
        self._llm: dict[UUID, tuple[str | None, str, float]] = {}
        self._tools: dict[UUID, tuple[str | None, str, float]] = {}

    # --- nodes
    def on_chain_start(
        self,
        serialized: dict[str, Any] | None,
        inputs: Any,
        *,
        run_id: UUID,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        node = (metadata or {}).get("langgraph_node")
        if node is not None and kwargs.get("name") == node:
            self._nodes[run_id] = (node, time.perf_counter())

    def _end_node(self, run_id: UUID) -> None:
        started = self._nodes.pop(run_id, None)
        if started is not None:
            self.trace.nodes.append(NodeSpan(started[0], started[1], time.perf_counter()))

    def on_chain_end(self, outputs: Any, *, run_id: UUID, **kwargs: Any) -> None:
        self._end_node(run_id)

    def on_chain_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        # GraphInterrupt (confirmation) also ends here: the node's time until the pause counts.
        self._end_node(run_id)

    # --- model calls
    def on_chat_model_start(
        self,
        serialized: dict[str, Any] | None,
        messages: Any,
        *,
        run_id: UUID,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        md = metadata or {}
        model = str(md.get("model") or md.get("ls_model_name") or "unknown")
        self._llm[run_id] = (md.get("langgraph_node"), model, time.perf_counter())

    def on_llm_start(
        self,
        serialized: dict[str, Any] | None,
        prompts: list[str],
        *,
        run_id: UUID,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self.on_chat_model_start(serialized, prompts, run_id=run_id, metadata=metadata)

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        started = self._llm.pop(run_id, None)
        if started is None:
            return
        node, model, t0 = started
        usage = Usage()
        for gens in response.generations:
            for gen in gens:
                message = getattr(gen, "message", None)
                if message is not None and getattr(message, "usage_metadata", None):
                    usage = Usage.from_metadata(dict(message.usage_metadata))
        self.trace.llm_calls.append(
            LlmCall(node, model, t0, time.perf_counter(), usage, self.pricing.cost(model, usage))
        )

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        started = self._llm.pop(run_id, None)
        if started is not None:
            node, model, t0 = started
            self.trace.llm_calls.append(
                LlmCall(node, model, t0, time.perf_counter(), Usage(), 0.0, error=True)
            )

    # --- tools
    def on_tool_start(
        self,
        serialized: dict[str, Any] | None,
        input_str: str,
        *,
        run_id: UUID,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        name = kwargs.get("name") or (serialized or {}).get("name") or "tool"
        self._tools[run_id] = ((metadata or {}).get("langgraph_node"), name, time.perf_counter())

    def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        started = self._tools.pop(run_id, None)
        if started is not None:
            node, name, t0 = started
            self.trace.tools.append(ToolSpan(node, name, time.perf_counter() - t0))

    def on_tool_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self.on_tool_end(None, run_id=run_id)


# ------------------------------------------------------------------------------ Langfuse


def _mask(*, data: Any, **_: Any) -> Any:
    """Langfuse mask: PII redaction on every string of a trace payload."""
    if isinstance(data, str):
        return redact(data)
    if isinstance(data, dict):
        return {k: _mask(data=v) for k, v in data.items()}
    if isinstance(data, list | tuple):
        return [_mask(data=v) for v in data]
    return data


_langfuse_ready: bool | None = None


def langfuse_enabled(settings: Settings) -> bool:
    """Initialise the Langfuse client once (keys from the settings); False if not configured."""
    global _langfuse_ready
    if _langfuse_ready is not None:
        return _langfuse_ready
    if not (settings.langfuse_public_key and settings.langfuse_secret_key):
        _langfuse_ready = False
        return False
    try:
        from langfuse import Langfuse
        from langfuse.span_filter import is_langfuse_span

        Langfuse(
            public_key=settings.langfuse_public_key.get_secret_value(),
            secret_key=settings.langfuse_secret_key.get_secret_value(),
            host=settings.langfuse_host or "http://localhost:3000",
            environment=settings.environment,
            mask=_mask,
            # Only the LangChain/LangGraph spans: the Anthropic SDK emits its own OpenTelemetry
            # spans, which would duplicate every model call (and bypass the mask).
            should_export_span=is_langfuse_span,
        )
        _langfuse_ready = True
    except Exception as exc:  # tracing must never stop the service
        log.warning("Langfuse disabled: %s", type(exc).__name__)
        _langfuse_ready = False
    return _langfuse_ready


def langfuse_handler(settings: Settings, trace_id: str) -> BaseCallbackHandler | None:
    """A Langfuse callback for one turn; its trace id is ours (logs and traces line up)."""
    if not langfuse_enabled(settings):
        return None
    from langfuse.langchain import CallbackHandler

    assert settings.langfuse_public_key is not None
    return CallbackHandler(
        public_key=settings.langfuse_public_key.get_secret_value(),
        trace_context={"trace_id": trace_id},
    )


def flush_langfuse() -> None:
    if _langfuse_ready:
        from langfuse import get_client

        get_client().flush()
