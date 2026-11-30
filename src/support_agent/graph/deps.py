"""Process-level dependencies of the graph (models, retriever, database, clock).

Nodes get them through a closure in `build_graph`, so tests swap in fake models and a stub
knowledge search without patching. Per-request identity is *not* here: it lives in the state
(`ticket.customer_id`, set by the API from the verified token).
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Protocol

from langchain_core.language_models import BaseChatModel
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from support_agent.config import Settings, Tier
from support_agent.rag.answer_cache import AnswerCache
from support_agent.rag.confidence import Calibration, load_calibration
from support_agent.rag.retrieval import RetrievalResult

if TYPE_CHECKING:
    from support_agent.graph.state import GraphState


class NodeFn(Protocol):
    """An async graph node (named `state` parameter, as LangGraph's node protocol expects)."""

    def __call__(self, state: GraphState) -> Awaitable[dict[str, Any]]: ...


class KnowledgeSearch(Protocol):
    async def embed_query(self, query: str) -> list[float]: ...

    async def kb_version(self) -> int: ...

    def prefetch(self, query: str, *, query_embedding: list[float] | None = None) -> None: ...

    async def retrieve(
        self, query: str, *, query_embedding: list[float] | None = None
    ) -> RetrievalResult: ...


class Memory(Protocol):
    """Long-term memory port (`support_agent.memory.LongTermMemory`)."""

    async def recall(self, tenant_id: str, customer_id: str, query: str) -> list[str]: ...

    async def after_turn(self, ticket_id: str) -> None: ...


class NoMemory:
    """No long-term memory (tests, anonymous demos, `MEMORY_ENABLED=false`)."""

    async def recall(self, tenant_id: str, customer_id: str, query: str) -> list[str]:
        return []

    async def after_turn(self, ticket_id: str) -> None:
        return None


def utcnow() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True)
class GraphDeps:
    settings: Settings
    small: BaseChatModel
    large: BaseChatModel
    knowledge: KnowledgeSearch
    session_factory: async_sessionmaker[AsyncSession]
    now: Callable[[], datetime] = utcnow
    memory: Memory = field(default_factory=NoMemory)
    calibration: Calibration = field(default_factory=Calibration.provisional)
    answer_cache: AnswerCache | None = None  # semantic cache of generic KB answers (M9)

    @classmethod
    def from_settings(
        cls, settings: Settings, session_factory: async_sessionmaker[AsyncSession]
    ) -> GraphDeps:
        """Real models and retriever, all built through the model factory (`llm.py`)."""
        from support_agent import llm
        from support_agent.rag.rerank import build_reranker_with_fallback
        from support_agent.rag.retrieval import Retriever

        reranker = build_reranker_with_fallback(settings)
        retriever = Retriever(
            session_factory,
            llm.embeddings(settings),
            reranker,
            settings.default_tenant,
            llm.embedding_identity(settings),
        )
        return cls(
            settings=settings,
            small=llm.chat_model(Tier.SMALL, settings=settings),
            large=llm.chat_model(Tier.LARGE, temperature=0.2, settings=settings),
            knowledge=retriever,
            session_factory=session_factory,
            calibration=calibration_for(settings, reranker.name),
            answer_cache=AnswerCache(
                settings.answer_cache_min_similarity,
                settings.answer_cache_ttl_s,
                settings.answer_cache_size,
            )
            if settings.answer_cache_enabled
            else None,
        )


def model_identity(settings: Settings, reranker: str) -> dict[str, str]:
    """What a calibration depends on: re-fit when any of these change."""
    from support_agent import llm

    large, small = (llm.resolve_model(t, settings) for t in (Tier.LARGE, Tier.SMALL))
    return {
        "large": large.model,  # the profile (proxy or direct) does not change the model
        "small": small.model,
        "reranker": reranker,
        "embedding": llm.embedding_identity(settings),
    }


def calibration_for(settings: Settings, reranker: str) -> Calibration:
    cal = load_calibration(settings.calibration_file, model_identity(settings, reranker))
    return cal.with_overrides(
        classifier_min_confidence=settings.classifier_min_confidence,
        evidence_min_score=settings.evidence_min_score,
        answer_min_confidence=settings.answer_min_confidence,
    )
