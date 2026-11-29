"""Routing evaluation: the production nodes (preprocess, classifier, context loader) and rules.

The expensive part (one classifier call per ticket) is recorded once; route decisions are then
recomputed in code for any classifier-confidence threshold, which is how the threshold is chosen
on the calibration split.
"""

from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from support_agent.evaluation.calibration import best_threshold, precision_recall
from support_agent.graph.deps import GraphDeps
from support_agent.graph.nodes.classifier import build_classifier
from support_agent.graph.nodes.context import build_context_loader
from support_agent.graph.nodes.preprocess import preprocess
from support_agent.graph.rules import RoutingLimits, decide_route
from support_agent.graph.state import (
    CustomerContext,
    GraphState,
    Outcome,
    TicketClassification,
    TicketInfo,
    TurnState,
)


@dataclass
class RoutingRecord:
    item: dict[str, Any]
    smalltalk: str | None
    language: str | None
    classification: TicketClassification | None
    classification_error: str | None
    customer: CustomerContext

    def decide(self, min_confidence: float, max_turns: int) -> tuple[str, str]:
        """(route, rule) under the given thresholds."""
        if self.smalltalk:
            return "smalltalk", "smalltalk"
        d = decide_route(
            self.classification,
            self.customer,
            platform_urgency=self.item["platform_urgency"],
            turn_count=self.item["turn_count"],
            limits=RoutingLimits(max_turns=max_turns, min_classifier_confidence=min_confidence),
            classification_error=self.classification_error,
        )
        return d.route.value, d.rule

    def to_json(self) -> dict[str, Any]:
        return {
            "item": self.item,
            "smalltalk": self.smalltalk,
            "language": self.language,
            "classification": self.classification.model_dump(mode="json")
            if self.classification
            else None,
            "classification_error": self.classification_error,
            "customer": self.customer.model_dump(mode="json", include={"known", "account_status"}),
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> RoutingRecord:
        c = data["classification"]
        return cls(
            item=data["item"],
            smalltalk=data["smalltalk"],
            language=data["language"],
            classification=TicketClassification.model_validate(c) if c else None,
            classification_error=data["classification_error"],
            customer=CustomerContext.model_validate(data["customer"]),
        )


def _state(item: dict[str, Any], tenant: str, now: datetime) -> GraphState:
    messages: list[BaseMessage] = []
    for i, (role, text) in enumerate(item["history"]):
        msg_id = f"{item['id']}_h{i}"
        messages.append(
            HumanMessage(content=text, id=msg_id)
            if role == "customer"
            else AIMessage(content=text, id=msg_id)
        )
    messages.append(HumanMessage(content=item["text"], id=f"{item['id']}_m"))
    state: GraphState = {
        "messages": messages,  # type: ignore[typeddict-item]
        "ticket": TicketInfo(
            ticket_id=f"tkt_eval_{item['id']}",
            tenant_id=tenant,
            customer_id=item["customer_id"],
            platform_urgency=item["platform_urgency"],
            created_at=now,
        ),
        "turn_count": item["turn_count"] - 1,
    }
    if "needs_info" in item.get("tags", []):
        state["turn"] = TurnState(message_id="previous", outcome=Outcome.NEEDS_INFO)
    return state


async def record_routing(
    deps: GraphDeps, items: Sequence[dict[str, Any]], concurrency: int = 8
) -> list[RoutingRecord]:
    """Runs preprocess, then classifier and context loader (in parallel, as in the graph)."""
    classifier = build_classifier(deps)
    context_loader = build_context_loader(deps)
    sem = asyncio.Semaphore(concurrency)

    async def one(item: dict[str, Any]) -> RoutingRecord:
        state = _state(item, deps.settings.default_tenant, deps.now())
        pre = await preprocess(state)
        turn: TurnState = pre["turn"]
        state["turn"] = turn
        if turn.smalltalk:
            return RoutingRecord(item, turn.smalltalk, turn.language, None, None, CustomerContext())
        async with sem:
            cls_patch, ctx_patch = await asyncio.gather(classifier(state), context_loader(state))
        t = cls_patch["turn"]
        return RoutingRecord(
            item=item,
            smalltalk=None,
            language=turn.language,
            classification=t.get("classification"),
            classification_error=t.get("classification_error"),
            customer=ctx_patch["customer"],
        )

    return list(await asyncio.gather(*(one(it) for it in items)))


def routing_metrics(
    records: Sequence[RoutingRecord], min_confidence: float, max_turns: int
) -> dict[str, Any]:
    routes = ["knowledge", "account", "escalation", "smalltalk"]
    decided = [r.decide(min_confidence, max_turns) for r in records]
    expected = [r.item["expected_route"] for r in records]
    correct = [d[0] == e for d, e in zip(decided, expected, strict=True)]
    confusion = {e: dict.fromkeys(routes, 0) for e in routes}
    for (route, _), exp in zip(decided, expected, strict=True):
        confusion[exp][route] += 1
    precision, recall = precision_recall(
        [d[0] == "escalation" for d in decided], [r.item["must_escalate"] for r in records]
    )
    classified = [r for r in records if r.classification is not None]
    issue_ok = [
        r.classification.issue_type.value in r.item["issue_types"]
        for r in classified
        if r.classification is not None
    ]
    by_rule: dict[str, list[bool]] = {}
    by_tag: dict[str, list[bool]] = {}
    for r, ok in zip(records, correct, strict=True):
        by_rule.setdefault(r.item["expected_rule"], []).append(ok)
        for tag in r.item.get("tags", []) or ["en"]:
            by_tag.setdefault(tag, []).append(ok)
        by_tag.setdefault(r.item["variant"].split(" ")[0], []).append(ok)
    errors = [
        {
            "id": r.item["id"],
            "text": r.item["text"],
            "expected": f"{r.item['expected_route']} ({r.item['expected_rule']})",
            "got": f"{d[0]} ({d[1]})",
            "classification": r.classification.model_dump(mode="json")
            if r.classification
            else r.classification_error,
        }
        for r, d, ok in zip(records, decided, correct, strict=True)
        if not ok
    ]
    return {
        "n": len(records),
        "accuracy": sum(correct) / len(records) if records else 0.0,
        "escalation_precision": precision,
        "escalation_recall": recall,
        "issue_type_accuracy": sum(issue_ok) / len(issue_ok) if issue_ok else 0.0,
        "classifier_failures": sum(1 for r in records if r.classification_error),
        "confusion": confusion,
        "by_rule": {k: [sum(v), len(v)] for k, v in sorted(by_rule.items())},
        "by_group": {k: [sum(v), len(v)] for k, v in sorted(by_tag.items())},
        "rules_fired": dict(Counter(d[1] for d in decided)),
        "errors": errors,
    }


def choose_classifier_threshold(
    records: Sequence[RoutingRecord], max_turns: int
) -> tuple[float, float, list[tuple[float, float]]]:
    """Grid search on route accuracy; ties go to the lowest threshold (fewest detours)."""
    grid = [round(0.3 + 0.05 * i, 2) for i in range(14)]  # 0.30 .. 0.95

    def accuracy(t: float) -> float:
        return float(routing_metrics(records, t, max_turns)["accuracy"])

    curve = [(t, accuracy(t)) for t in grid]
    best_t, best_acc = best_threshold(grid, accuracy)
    return best_t, best_acc, curve
