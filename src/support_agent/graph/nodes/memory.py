"""memory_consolidation (no LLM in the graph path): hand a closed ticket to long-term memory.

The summary and preferences are written by `LongTermMemory` in the background, so the reply is not
delayed and a memory failure cannot break the conversation. Only resolved or escalated turns of a
known customer are consolidated; open tickets are picked up later by `consolidate_idle`.
"""

from __future__ import annotations

from typing import Any

from support_agent.graph.common import log_decision, turn_of
from support_agent.graph.deps import GraphDeps, NodeFn
from support_agent.graph.state import GraphState, Outcome

CLOSING = frozenset({Outcome.RESOLVED, Outcome.ESCALATED})


def build_memory_consolidation(deps: GraphDeps) -> NodeFn:
    async def memory_consolidation(state: GraphState) -> dict[str, Any]:
        ticket = state["ticket"]
        outcome = turn_of(state).outcome
        if ticket.customer_id is None or outcome not in CLOSING:
            return {}
        try:
            await deps.memory.after_turn(ticket.ticket_id)
        except Exception as exc:  # never fail the turn because of memory
            log_decision(state, "memory_consolidation", "failed", error=repr(exc)[:300])
            return {}
        log_decision(state, "memory_consolidation", "scheduled", outcome=outcome)
        return {}

    return memory_consolidation
