"""The support graph (supervisor pattern) and its persistent checkpointer.

    START → preprocess ─┬─ small talk ─────────────────────────────────► smalltalk ──┐
                        └─► classifier ║ context_loader ║ query_builder (parallel)    │
                                         └──────────► supervisor ◄──── hand-off (once)  │
                                 ┌──────────────┬──────┴───────┐                      │
                            knowledge        account ⇄ tools(interrupt)   escalation  │
                                 └── answer ────┴── reply ──────┴──────────► persist ◄─┘
                                                                  → memory_consolidation → END

One thread per ticket (`thread_id = ticket_id`); `PostgresSaver` keeps it across restarts.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from support_agent.graph.common import turn_of
from support_agent.graph.deps import GraphDeps
from support_agent.graph.nodes.account import (
    after_account,
    after_tools,
    build_account_agent,
    build_tools_node,
)
from support_agent.graph.nodes.classifier import build_classifier
from support_agent.graph.nodes.context import build_context_loader, build_query_builder
from support_agent.graph.nodes.escalation import build_escalation_agent
from support_agent.graph.nodes.knowledge import after_specialist, build_knowledge_agent
from support_agent.graph.nodes.memory import build_memory_consolidation
from support_agent.graph.nodes.persist import build_persist
from support_agent.graph.nodes.preprocess import build_preprocess
from support_agent.graph.nodes.smalltalk import smalltalk_reply
from support_agent.graph.nodes.supervisor import after_supervisor, build_supervisor
from support_agent.graph.state import STATE_TYPES, GraphState

FAN_OUT = ["classifier", "context_loader", "query_builder"]

type SupportGraph = CompiledStateGraph[GraphState, None, GraphState, GraphState]


def after_preprocess(state: GraphState) -> str | list[str]:
    return "smalltalk" if turn_of(state).smalltalk else FAN_OUT


def build_graph(
    deps: GraphDeps, checkpointer: BaseCheckpointSaver[Any] | None = None
) -> SupportGraph:
    g = StateGraph[GraphState, None, GraphState, GraphState](GraphState)
    g.add_node("preprocess", build_preprocess(deps))
    g.add_node("smalltalk", smalltalk_reply)
    g.add_node("classifier", build_classifier(deps))
    g.add_node("context_loader", build_context_loader(deps))
    g.add_node("query_builder", build_query_builder(deps))
    g.add_node("supervisor", build_supervisor(deps))
    g.add_node("knowledge", build_knowledge_agent(deps))
    g.add_node("account", build_account_agent(deps))
    g.add_node("tools", build_tools_node(deps))
    g.add_node("escalation", build_escalation_agent(deps))
    g.add_node("persist", build_persist(deps))
    g.add_node("memory_consolidation", build_memory_consolidation(deps))

    g.add_edge(START, "preprocess")
    g.add_conditional_edges("preprocess", after_preprocess, ["smalltalk", *FAN_OUT])
    g.add_edge(FAN_OUT, "supervisor")  # waits for all three
    g.add_conditional_edges("supervisor", after_supervisor, ["knowledge", "account", "escalation"])
    g.add_conditional_edges("knowledge", after_specialist, ["supervisor", "escalation", "persist"])
    g.add_conditional_edges(
        "account", after_account, ["tools", "supervisor", "escalation", "persist"]
    )
    g.add_conditional_edges("tools", after_tools, ["account", "escalation"])
    g.add_edge("smalltalk", "persist")
    g.add_edge("escalation", "persist")
    g.add_edge("persist", "memory_consolidation")
    g.add_edge("memory_consolidation", END)
    return g.compile(checkpointer=checkpointer)


def serializer() -> JsonPlusSerializer:
    """Checkpoint serializer that may revive exactly our state types (msgpack allow-list)."""
    return JsonPlusSerializer(allowed_msgpack_modules=list(STATE_TYPES))


@asynccontextmanager
async def postgres_checkpointer(dsn: str) -> AsyncIterator[AsyncPostgresSaver]:
    """`AsyncPostgresSaver` on a libpq DSN (`Settings.psycopg_dsn`); creates its tables."""
    async with AsyncPostgresSaver.from_conn_string(dsn, serde=serializer()) as saver:
        await saver.setup()
        yield saver
