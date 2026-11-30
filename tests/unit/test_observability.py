"""Tracing (node spans, model calls, cost), JSON logs with trace ids, Prometheus metrics."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, TypedDict

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph
from prometheus_client import generate_latest

from support_agent.api.metrics import Metrics
from support_agent.observability.logging import JsonFormatter, RedactingFilter, log_context
from support_agent.observability.tracing import (
    Price,
    Pricing,
    TurnTracer,
    Usage,
    _mask,
)

HAIKU = Price(input=0.10, output=0.50, cache_read=0.01, cache_write_5m=0.125, cache_write_1h=0.20)
PRICING = Pricing({"claude-haiku-5-5": HAIKU})

ANTHROPIC_USAGE = {
    "input_tokens": 2000,  # LangChain adds the cached parts to Anthropic's uncached count
    "output_tokens": 100,
    "total_tokens": 2100,
    "input_token_details": {
        "cache_read": 1500,
        "cache_creation": 0,
        "ephemeral_5m_input_tokens": 400,
        "ephemeral_1h_input_tokens": 0,
    },
}


def test_usage_from_anthropic_and_openai_metadata() -> None:
    u = Usage.from_metadata(ANTHROPIC_USAGE)
    assert (u.input, u.cache_read, u.cache_write_5m, u.uncached_input) == (2000, 1500, 400, 100)
    openai = Usage.from_metadata(
        {"input_tokens": 3000, "output_tokens": 50, "input_token_details": {"cache_read": 2048}}
    )
    assert (openai.uncached_input, openai.cache_read, openai.cache_write) == (952, 2048, 0)
    assert Usage.from_metadata(None) == Usage()


def test_cost_prices_each_token_kind() -> None:
    u = Usage.from_metadata(ANTHROPIC_USAGE)
    expected = (100 * 0.10 + 1500 * 0.01 + 400 * 0.125 + 100 * 0.50) / 1e6
    assert PRICING.cost("anthropic:claude-haiku-5-5", u) == pytest.approx(expected)
    assert PRICING.cost("vocareum:gpt-5.5", u) is None  # unknown price: n/a, not zero


def test_price_file_loads(tmp_path: Path) -> None:
    path = tmp_path / "prices.json"
    path.write_text(
        json.dumps(
            {
                "source": "test",
                "models": {
                    "m": {
                        "input": 1,
                        "output": 2,
                        "cache_read": 0.1,
                        "cache_write_5m": 1.25,
                        "cache_write_1h": 2,
                    }
                },
            }
        )
    )
    pricing = Pricing.load(path)
    assert pricing.cost("m", Usage(input=1_000_000)) == pytest.approx(1.0)
    assert pricing.source == "test"


class _S(TypedDict, total=False):
    text: str


def _graph(model: GenericFakeChatModel) -> Any:
    async def think(state: _S) -> _S:
        reply = await model.ainvoke("hi")
        return {"text": str(reply.content)}

    async def other(state: _S) -> _S:
        return {}

    g = StateGraph(_S)
    g.add_node("think", think)
    g.add_node("other", other)
    g.add_edge(START, "think")
    g.add_edge(START, "other")
    g.add_edge("think", END)
    g.add_edge("other", END)
    return g.compile()


async def test_tracer_records_nodes_model_calls_and_cost() -> None:
    message = AIMessage(content="hello", usage_metadata=ANTHROPIC_USAGE)  # type: ignore[arg-type]
    model = GenericFakeChatModel(
        messages=iter([message]), metadata={"model": "anthropic:claude-haiku-5-5"}
    )
    tracer = TurnTracer("t" * 32, PRICING)
    await _graph(model).ainvoke({}, {"callbacks": [tracer]})
    trace = tracer.trace
    assert set(trace.node_seconds()) == {"think", "other"}  # internal runs are not nodes
    [llm] = trace.llm_calls
    assert (llm.node, llm.model) == ("think", "anthropic:claude-haiku-5-5")
    assert llm.usage.cache_read == 1500
    assert trace.cost_usd == pytest.approx(PRICING.cost(llm.model, llm.usage))
    total, wall = trace.parallel_saving(["think", "other"]) or (0.0, 0.0)
    assert wall <= total + 1e-6
    assert trace.to_dict()["llm_calls"][0]["usage"]["cache_read"] == 1500


async def test_unknown_model_price_makes_the_total_unknown() -> None:
    model = GenericFakeChatModel(messages=iter([AIMessage(content="x")]), metadata={"model": "x:y"})
    tracer = TurnTracer("t" * 32, PRICING)
    await _graph(model).ainvoke({}, {"callbacks": [tracer]})
    assert tracer.trace.cost_usd is None


def test_langfuse_mask_redacts_nested_strings() -> None:
    data = {"input": [{"content": "mail me at anna@example.com"}], "n": 3}
    assert _mask(data=data) == {"input": [{"content": "mail me at [EMAIL]"}], "n": 3}


# ------------------------------------------------------------------------------ logging


def _record(msg: str, **extra: Any) -> logging.LogRecord:
    record = logging.LogRecord("support_agent.graph", logging.INFO, __file__, 1, msg, None, None)
    for k, v in extra.items():
        setattr(record, k, v)
    return record


def test_json_log_has_ids_fields_and_no_pii() -> None:
    log_context(trace_id="abc123", ticket_id="tkt_1")
    record = _record(
        "decided",
        fields={"node": "knowledge", "event": "decided", "data": {"email": "a.b@example.com"}},
    )
    RedactingFilter().filter(record)
    line = json.loads(JsonFormatter().format(record))
    assert line["trace_id"] == "abc123"
    assert line["ticket_id"] == "tkt_1"
    assert line["node"] == "knowledge"
    assert line["data"]["email"] == "[EMAIL]"
    log_context(trace_id=None, ticket_id=None)


async def test_json_log_inside_a_graph_run_takes_the_run_ids() -> None:
    lines: list[dict[str, Any]] = []

    async def node(state: _S) -> _S:
        lines.append(json.loads(JsonFormatter().format(_record("inside"))))
        return {}

    g = StateGraph(_S)
    g.add_node("n", node)
    g.add_edge(START, "n")
    await g.compile().ainvoke({}, {"metadata": {"trace_id": "run-trace", "ticket_id": "tkt_9"}})
    assert (lines[0]["trace_id"], lines[0]["ticket_id"]) == ("run-trace", "tkt_9")
    assert lines[0]["message"] == "inside"


# ------------------------------------------------------------------------------ metrics


async def test_metrics_from_a_trace_and_cache_hit_ratio() -> None:
    message = AIMessage(content="hello", usage_metadata=ANTHROPIC_USAGE)  # type: ignore[arg-type]
    model = GenericFakeChatModel(
        messages=iter([message]), metadata={"model": "anthropic:claude-haiku-5-5"}
    )
    tracer = TurnTracer("t" * 32, PRICING)
    await _graph(model).ainvoke({}, {"callbacks": [tracer]})
    metrics = Metrics()
    metrics.add_cache_source(lambda: {"answer": (3, 1)})
    metrics.observe_trace(tracer.trace, "knowledge")
    text = generate_latest(metrics.registry).decode()
    assert 'support_node_seconds_count{node="think"} 1.0' in text
    assert (
        'support_llm_tokens_total{kind="cache_read",model="anthropic:claude-haiku-5-5"} 1500.0'
        in text
    )
    assert 'support_cache_hit_ratio{cache="answer"} 0.75' in text
    assert 'support_turn_cost_usd_count{handled_by="knowledge"} 1.0' in text
