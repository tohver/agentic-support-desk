"""Deterministic stand-ins for the LLMs and the knowledge search.

`ScriptedChatModel` is a real LangChain `BaseChatModel`, so the graph runs its production code
paths (`with_structured_output`, `bind_tools`, retries, tool-call parsing). A `Brain` decides what
each call returns: structured outputs by schema name, and a queue of steps for the tool agent.
"""

from __future__ import annotations

import itertools
from collections import deque
from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import BaseModel, Field

from support_agent.graph.nodes.escalation import HandoffNote
from support_agent.graph.nodes.knowledge import KnowledgeAnswer
from support_agent.graph.state import IssueType, TicketClassification
from support_agent.memory.consolidation import SameMemory, TicketMemory
from support_agent.rag.grounding import GroundingCheck, SentenceVerdict
from support_agent.rag.query import StandaloneQuestion
from support_agent.rag.retrieval import ContextBlock, RetrievalResult, RetrievedChunk

_ids = itertools.count(1)


def call(name: str, **args: Any) -> dict[str, Any]:
    return {"name": name, "args": args, "id": f"call_{next(_ids)}", "type": "tool_call"}


def reply(text: str, outcome: str = "resolved", **flags: Any) -> dict[str, Any]:
    """The account agent's final `AccountReply` tool call."""
    return call("AccountReply", reply=text, outcome=outcome, **flags)


def classification(**overrides: Any) -> TicketClassification:
    base: dict[str, Any] = {
        "issue_type": IssueType.MEMBERSHIP,
        "urgency": "low",
        "sentiment": "neutral",
        "complexity": "simple",
        "requires_account_action": False,
        "human_requested": False,
        "summary": "Customer asks about the membership.",
        "confidence": 0.9,
    }
    return TicketClassification(**(base | overrides))


def answer(**overrides: Any) -> KnowledgeAnswer:
    base: dict[str, Any] = {
        "answer": "You can freeze your membership for up to 60 days a year in the app.",
        "cited_sources": [1],
        "answerable": True,
        "needs_clarification": False,
        "policy_requires_human": False,
        "needs_account_data": False,
    }
    return KnowledgeAnswer(**(base | overrides))


Step = Sequence[dict[str, Any]] | Callable[[list[BaseMessage]], Sequence[dict[str, Any]]]


class Brain:
    """Scripted behaviour of all models in one graph run."""

    def __init__(self) -> None:
        self.classification: TicketClassification | Exception = classification()
        self.answers: deque[KnowledgeAnswer | Exception] = deque()
        self.default_answer: KnowledgeAnswer = answer()
        self.note: HandoffNote | Exception = HandoffNote(
            summary="Customer needs help from a specialist.", next_step="Call the customer."
        )
        self.rewrite: Callable[[str], str] = lambda q: q
        self.unsupported_sentences: set[int] = set()  # groundedness check verdicts
        self.agent_steps: deque[Step] = deque()
        # long-term memory extraction: queued results, then a generic summary
        self.memories: deque[TicketMemory | Exception] = deque()
        self.same: deque[SameMemory | Exception] = deque()  # dedup confirmations (default: none)
        self.calls: list[tuple[str, list[BaseMessage]]] = []  # (bound tool/schema, messages)

    def called(self, name: str) -> int:
        return sum(1 for n, _ in self.calls if n == name)

    def _structured(self, name: str, messages: list[BaseMessage]) -> BaseModel:
        value: BaseModel | Exception
        if name == "TicketClassification":
            value = self.classification
        elif name == "KnowledgeAnswer":
            value = self.answers.popleft() if self.answers else self.default_answer
        elif name == "HandoffNote":
            value = self.note
        elif name == "GroundingCheck":
            prompt = str(messages[-1].content)
            n = prompt.split("Answer sentences:", 1)[1].count("\n")
            value = GroundingCheck(
                verdicts=[
                    SentenceVerdict(n=i, supported=i not in self.unsupported_sentences)
                    for i in range(1, n + 1)
                ]
            )
        elif name == "TicketMemory":
            value = (
                self.memories.popleft()
                if self.memories
                else TicketMemory(summary="The customer asked a question and got an answer.")
            )
        elif name == "SameMemory":
            value = self.same.popleft() if self.same else SameMemory()
        elif name == "StandaloneQuestion":
            prompt = str(messages[-1].content)
            last = prompt.rsplit("<message>", 1)[-1].split("</message>", 1)[0]
            value = StandaloneQuestion(question=self.rewrite(last))
        else:
            raise AssertionError(f"unexpected structured call {name}")
        if isinstance(value, Exception):
            raise value
        return value

    def __call__(self, messages: list[BaseMessage], tools: list[str]) -> AIMessage:
        if len(tools) == 1:  # with_structured_output binds exactly the schema
            self.calls.append((tools[0], messages))
            obj = self._structured(tools[0], messages)
            return AIMessage(content="", tool_calls=[call(tools[0], **obj.model_dump(mode="json"))])
        self.calls.append(("agent", messages))
        if not self.agent_steps:
            raise AssertionError("account agent called more often than scripted")
        step = self.agent_steps.popleft()
        calls = step(messages) if callable(step) else step
        return AIMessage(content="", tool_calls=[dict(c) for c in calls])  # type: ignore[misc]


class ScriptedChatModel(BaseChatModel):
    brain: Any
    bound: list[str] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> ScriptedChatModel:  # type: ignore[override]
        names = [convert_to_openai_tool(t)["function"]["name"] for t in tools]
        return self.model_copy(update={"bound": names})

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        message = self.brain(list(messages), self.bound)
        return ChatResult(generations=[ChatGeneration(message=message)])


def tool_results(messages: list[BaseMessage]) -> list[str]:
    return [str(m.content) for m in messages if isinstance(m, ToolMessage)]


# --- knowledge search ---------------------------------------------------------------------


class StubKnowledge:
    """Returns one fixed article; `top_score` controls the evidence gate."""

    def __init__(self) -> None:
        self.top_score = 0.92
        self.queries: list[str] = []
        self.prefetched: list[str] = []
        self.fail = False

    async def embed_query(self, query: str) -> list[float]:
        return [0.1] * 8

    async def kb_version(self) -> int:
        return 1

    def prefetch(self, query: str, *, query_embedding: list[float] | None = None) -> None:
        self.prefetched.append(query)

    async def retrieve(
        self, query: str, *, query_embedding: list[float] | None = None
    ) -> RetrievalResult:
        if self.fail:
            raise RuntimeError("index unavailable")
        self.queries.append(query)
        chunk = RetrievedChunk(
            chunk_id=101,
            document_slug="freeze-membership",
            title="Freezing your membership",
            category="membership",
            section_path="How to freeze",
            text="You can freeze your membership for up to 60 days per year in the app.",
            contextual_header="Freezing your membership > How to freeze.",
            parent_text="Freeze for up to 60 days per year. Freezing costs nothing.",
            rerank_score=self.top_score,
        )
        second = chunk.model_copy(update={"chunk_id": 102, "rerank_score": self.top_score / 3})
        block = ContextBlock(
            document_slug=chunk.document_slug,
            title=chunk.title,
            chunk_ids=[101, 102],
            sections=["How to freeze"],
            text=chunk.parent_text,
            score=self.top_score,
            tokens=20,
        )
        return RetrievalResult(
            query=query,
            method="stub",
            kb_version=1,
            chunks=[chunk, second],
            context=[block],
            timings_ms={"total": 1.0},
        )
