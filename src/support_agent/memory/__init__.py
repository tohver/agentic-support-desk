"""Long-term memory per customer: ticket summaries and stated preferences (LangGraph store)."""

from support_agent.memory.consolidation import PreferenceKey, StatedPreference, TicketMemory
from support_agent.memory.store import (
    ConsolidationResult,
    LongTermMemory,
    MemoryIndexMismatchError,
    postgres_store,
)

__all__ = [
    "ConsolidationResult",
    "LongTermMemory",
    "MemoryIndexMismatchError",
    "PreferenceKey",
    "StatedPreference",
    "TicketMemory",
    "postgres_store",
]
