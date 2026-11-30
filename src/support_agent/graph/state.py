"""Graph state: one meaning per field, enums for routes and outcomes.

Per-message fields live in `TurnState`, which `preprocess` replaces at the start of every customer
message. Parallel nodes (classifier, context loader, query builder) return *patches* (plain dicts)
that the `merge_turn` reducer applies to the current turn, so they never overwrite each other.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Annotated, Any, Literal

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field
from typing_extensions import TypedDict


class Route(StrEnum):
    KNOWLEDGE = "knowledge"
    ACCOUNT = "account"
    ESCALATION = "escalation"
    SMALLTALK = "smalltalk"


class Outcome(StrEnum):
    RESOLVED = "resolved"
    NEEDS_INFO = "needs_info"
    AWAITING_CONFIRMATION = "awaiting_confirmation"  # reported while an interrupt is pending
    ESCALATED = "escalated"


class IssueType(StrEnum):
    """Mirrors the knowledge-base categories, plus `other`."""

    ACCOUNT = "account"
    APP = "app"
    BILLING = "billing"
    BOOKINGS = "bookings"
    CLASSES = "classes"
    CLUBS = "clubs"
    LOGIN = "login"
    MEMBERSHIP = "membership"
    PARTNERS = "partners"
    PERSONAL_TRAINING = "personal_training"
    PLANS = "plans"
    PRIVACY = "privacy"
    PROMOTIONS = "promotions"
    REFUNDS = "refunds"
    SUPPORT = "support"
    OTHER = "other"


Urgency = Literal["low", "medium", "high", "critical"]
Sentiment = Literal["positive", "neutral", "negative", "angry"]
Complexity = Literal["simple", "moderate", "complex"]
PlatformUrgency = Literal["low", "normal", "high", "critical"]
Priority = Literal["low", "normal", "high", "urgent"]


class TicketClassification(BaseModel):
    """Structured output of the classifier (small model)."""

    issue_type: IssueType = Field(description="main topic of the LATEST customer message")
    secondary_issue: IssueType | None = Field(
        None, description="a second, different topic in the same message, if any"
    )
    urgency: Urgency = Field(
        description="critical = locked out right before a class, money taken twice, safety issue"
    )
    sentiment: Sentiment
    complexity: Complexity = Field(
        description="simple = FAQ answer; moderate = needs account data or one action; "
        "complex = several issues, a dispute or legal threat"
    )
    requires_account_action: bool = Field(
        description="true if solving it needs THIS customer's own data, a change to their "
        "account (bookings, membership, payments, refunds) or live booking data (timetable "
        "search, free spots); false for general how-to questions"
    )
    human_requested: bool = Field(description="the customer explicitly asks for a human")
    customer_preferences: list[str] = Field(
        default_factory=list,
        description="lasting preferences stated in the message, e.g. 'prefers e-mail contact'",
    )
    summary: str = Field(description="one sentence, no personal data")
    confidence: float = Field(ge=0.0, le=1.0, description="how sure you are about issue_type")


class TicketInfo(BaseModel):
    """Set by the API from the verified identity and the channel; never by the LLM."""

    ticket_id: str
    tenant_id: str
    customer_id: str | None
    channel: str = "chat"
    platform_urgency: PlatformUrgency = "normal"
    created_at: datetime
    subject: str | None = None


class CustomerContext(BaseModel):
    known: bool = False
    first_name: str | None = None
    account_status: str | None = None
    status_reason: str | None = None
    language: str | None = None
    profile: dict[str, Any] = Field(default_factory=dict)  # compact projection for prompts
    recent_tickets: list[dict[str, Any]] = Field(default_factory=list)
    memories: list[str] = Field(default_factory=list)

    @property
    def blocked(self) -> bool:
        return self.account_status == "blocked"


class Handoff(BaseModel):
    """A specialist hands the message back to the supervisor (bounded re-routing)."""

    from_route: Route
    to_route: Route
    reason: str


class Citation(BaseModel):
    document_slug: str
    title: str
    sections: list[str]
    chunk_ids: list[int]


class EvidenceSummary(BaseModel):
    """What retrieval found, without the chunk texts (kept small in the checkpoint)."""

    query: str
    method: str
    top_score: float
    margin: float
    chunk_ids: list[int]
    timings_ms: dict[str, float]
    cache_hit: bool = False


class ToolCallRecord(BaseModel):
    tool: str
    args: dict[str, Any]
    ok: bool
    error: str | None = None
    message: str | None = None
    confirmed: bool | None = None  # None = no confirmation needed
    requires_escalation: bool = False
    escalation_reason: str | None = None


class EscalationInfo(BaseModel):
    team: str
    priority: str  # P1 | P2 | P3
    reason: str
    summary: str
    actions_taken: list[str]
    next_step: str
    response_time: str


class TurnState(BaseModel):
    """Everything that belongs to one customer message."""

    message_id: str
    text: str = ""  # PII-masked customer text, used in prompts and logs
    language: str | None = None
    smalltalk: str | None = None  # kind of small talk, e.g. "thanks"
    classification: TicketClassification | None = None
    classification_error: str | None = None
    standalone_query: str | None = None
    query_embedding: list[float] | None = None
    planned_route: Route | None = None
    route_reason: str | None = None
    priority: Priority | None = None
    handoff: Handoff | None = None
    reroute_count: int = 0
    handled_by: Route | None = None
    evidence: EvidenceSummary | None = None
    citations: list[Citation] = Field(default_factory=list)
    groundedness: float | None = None  # share of answer sentences supported by the citations
    confidence: float | None = None  # calibrated probability that the KB answer is correct
    tool_rounds: int = 0
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    escalation_trigger: str | None = None  # why a specialist/tool asked for a human
    escalation: EscalationInfo | None = None
    reply: str | None = None
    partial_reply: str | None = None  # KB answer to part of the question; the rest is escalated
    outcome: Outcome | None = None


def merge_turn(current: TurnState | None, update: TurnState | dict[str, Any]) -> TurnState:
    """Reducer: a `TurnState` replaces the turn, a dict patches fields of the current turn."""
    if isinstance(update, TurnState):
        return update
    if current is None:
        raise ValueError("turn patch applied before preprocess created the turn")
    return current.model_copy(update=update)


class GraphState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    ticket: TicketInfo
    customer: CustomerContext
    turn: Annotated[TurnState, merge_turn]
    turn_count: int


STATE_TYPES: tuple[type[Any], ...] = (
    Route,
    Outcome,
    IssueType,
    TicketClassification,
    TicketInfo,
    CustomerContext,
    Handoff,
    Citation,
    EvidenceSummary,
    ToolCallRecord,
    EscalationInfo,
    TurnState,
)
"""Types the checkpoint serializer may revive (msgpack allow-list)."""
