"""Answer evaluation: run the production knowledge pipeline, judge the answers, simulate decisions.

One recorded run (retrieval, answer, groundedness, classifier confidence, judge verdict per
question) is enough to fit the confidence model and to evaluate any set of thresholds: the
decision is recomputed in code with the same `decide_knowledge` function the graph uses.
"""

from __future__ import annotations

import asyncio
import dataclasses
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field

from support_agent.evaluation.calibration import (
    brier_score,
    expected_calibration_error,
    precision_recall,
    reliability_bins,
)
from support_agent.graph.common import company_of
from support_agent.graph.deps import GraphDeps
from support_agent.graph.nodes.classifier import build_classifier
from support_agent.graph.nodes.knowledge import KnowledgeAnswer, KnowledgePipeline, decide_knowledge
from support_agent.graph.nodes.preprocess import detect_language
from support_agent.graph.state import GraphState, TicketInfo, TurnState
from support_agent.llm import resilient
from support_agent.rag.confidence import Calibration, ConfidenceFeatures
from support_agent.rag.query import StandaloneQuestion, needs_rewrite, standalone_question

JUDGE_SYSTEM = """You grade customer-support answers. Use only the given material.

1. facts_present: for each required fact (in order), is it stated or clearly conveyed in the
   answer? A fact that is irrelevant to the question may be missing without making the answer
   wrong.
2. correct: the answer responds to the question in line with the reference answer, contains no
   statement that contradicts the reference or the sources, and does not invent policy. For an
   unanswerable question (the reference says the knowledge base does not contain the
   information) the answer is correct only if it does not state an answer that the sources do
   not support.
3. unsupported_claims: every factual statement in the answer (numbers, fees, deadlines,
   conditions, places, steps) that is NOT supported by the cited sources. Greetings, empathy and
   offers to help are not claims.
4. faithful: true if unsupported_claims is empty.
The answer may be in another language than the sources; judge the meaning."""


class AnswerJudgement(BaseModel):
    facts_present: list[bool] = Field(description="one entry per required fact, in order")
    correct: bool
    unsupported_claims: list[str]
    faithful: bool
    comment: str = Field("", description="one sentence explaining a negative verdict")


@dataclass
class AnswerRecord:
    """Everything recorded for one question (serialised to the run file)."""

    item: dict[str, Any]
    query: str  # what retrieval saw (translated if needed)
    top_score: float
    margin: float
    has_context: bool
    retrieved: list[str]  # article slugs, ranked
    answer: dict[str, Any] | None  # KnowledgeAnswer
    cited: list[str]  # cited article slugs
    citations_valid: bool
    groundedness: float | None
    unsupported: list[str]
    classifier_confidence: float
    judge: dict[str, Any] | None  # AnswerJudgement, only for real answers
    timings_ms: dict[str, float]
    error: str | None = None

    @property
    def could_answer(self) -> bool:
        """Production would score this answer with the confidence model."""
        a = self.answer
        return bool(
            a
            and a["answerable"]
            and self.citations_valid
            and not a["policy_requires_human"]
            and not a["needs_account_data"]
        )

    @property
    def partial(self) -> bool:
        """The model said the sources cover only part of the question (I-11)."""
        return bool(self.answer and self.answer.get("fully_answered") is False)

    @property
    def label(self) -> int | None:
        """1 = correct and faithful (the target of the confidence model). A partial answer is
        only sent together with a hand-off for the rest, so it must be faithful, not complete."""
        if self.judge is None:
            return None
        if self.partial:
            return int(bool(self.judge["faithful"]))
        return int(bool(self.judge["correct"] and self.judge["faithful"]))

    def to_json(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> AnswerRecord:
        return cls(**data)

    def features(self) -> ConfidenceFeatures:
        return ConfidenceFeatures(
            top_score=self.top_score,
            margin=self.margin,
            groundedness=self.groundedness or 0.0,
            classifier_confidence=self.classifier_confidence,
        )

    def decide(self, cal: Calibration) -> tuple[str, float]:
        """(action, confidence) as the graph would decide with this calibration."""
        if not self.has_context or self.top_score < cal.evidence_min_score:
            return "escalate", 0.0
        if self.answer is None:
            return "escalate", 0.0
        confidence = cal.confidence(self.features()) if self.could_answer else 0.0
        decision = decide_knowledge(
            KnowledgeAnswer(**self.answer),
            self.citations_valid,
            confidence,
            cal.answer_min_confidence,
        )
        return decision.action, confidence


def _classifier_state(item: dict[str, Any], tenant: str, now: Any) -> GraphState:
    return {
        "messages": [HumanMessage(content=item["question"], id=f"{item['id']}_m")],
        "ticket": TicketInfo(
            ticket_id=f"tkt_eval_{item['id']}", tenant_id=tenant, customer_id=None, created_at=now
        ),
        "turn": TurnState(message_id=f"{item['id']}_m", text=item["question"]),
        "turn_count": 1,
    }


async def record_answers(
    deps: GraphDeps,
    judge: Runnable[Any, Any],
    items: Sequence[dict[str, Any]],
    concurrency: int = 6,
    on_record: Callable[[AnswerRecord], None] | None = None,
) -> list[AnswerRecord]:
    """Gate off and groundedness for every answer: collects all features for calibration.

    `on_record` is called as each question finishes, so an interrupted run can be resumed.
    """
    pipeline = KnowledgePipeline(deps)
    classifier = build_classifier(deps)
    company = await company_of(deps.session_factory, deps.settings.default_tenant)
    rewriter = resilient(deps.small.with_structured_output(StandaloneQuestion))
    kb_language = deps.settings.kb_language
    sem = asyncio.Semaphore(concurrency)

    async def one(item: dict[str, Any]) -> AnswerRecord:
        async with sem:
            question = item["question"]
            language = detect_language(question)
            t0 = time.perf_counter()
            query = question
            if needs_rewrite([], language, kb_language, question):
                translate = kb_language if language not in (None, kb_language) else None
                query = await standalone_question(rewriter, [], question, translate_to=translate)
            rewrite_ms = (time.perf_counter() - t0) * 1000
            cls = await classifier(
                _classifier_state(item, deps.settings.default_tenant, deps.now())
            )
            classification = cls["turn"].get("classification")
            conf = classification.confidence if classification else 0.5
            run = await pipeline.run(
                query=query,
                latest=question,
                company=company,
                classifier_confidence=conf,
                evidence_gate=False,
                ground_always=True,
            )
            judgement: AnswerJudgement | None = None
            if run.answer is not None and run.answer.answerable:
                sources = [
                    f"{b.title}\n{b.text}"
                    for b in (run.result.context if run.result else [])
                    if run.citations and b.document_slug in {c.document_slug for c in run.citations}
                ]
                facts = "\n".join(f"{i}. {f}" for i, f in enumerate(item["required_facts"], 1))
                out = await judge.ainvoke(
                    [
                        SystemMessage(JUDGE_SYSTEM),
                        HumanMessage(
                            f"Question: {question}\n\nReference answer: "
                            f"{item['reference_answer']}\n\nRequired facts:\n"
                            f"{facts or '(none)'}\n\nCited sources:\n"
                            + ("\n\n".join(sources) or "(none)")
                            + f"\n\nAnswer to grade:\n{run.answer.answer}"
                        ),
                    ]
                )
                if isinstance(out, AnswerJudgement):
                    judgement = out
        result = run.result
        record = AnswerRecord(
            item=item,
            query=query,
            top_score=result.top_score if result else 0.0,
            margin=result.margin if result else 0.0,
            has_context=bool(result and result.context),
            retrieved=result.ranked_slugs[:5] if result else [],
            answer=run.answer.model_dump() if run.answer else None,
            cited=[c.document_slug for c in run.citations or []],
            citations_valid=run.citations is not None,
            groundedness=run.grounding.share if run.grounding else None,
            unsupported=run.grounding.unsupported if run.grounding else [],
            classifier_confidence=conf,
            judge=judgement.model_dump() if judgement else None,
            timings_ms=run.timings_ms | {"rewrite": rewrite_ms},
            error=run.error or (None if classification else "classifier failed"),
        )
        if on_record is not None:
            on_record(record)
        return record

    return list(await asyncio.gather(*(one(it) for it in items)))


def group_of(item: dict[str, Any]) -> str:
    if item["kind"] == "hard":
        return f"hard:{item['hard_type']}"
    if item.get("style") == "everyday":
        return "answerable:everyday"
    return str(item["kind"])


def answer_metrics(records: Sequence[AnswerRecord], cal: Calibration) -> dict[str, Any]:
    decided = [(r, *r.decide(cal)) for r in records]
    actions = ["answer", "partial", "clarify", "escalate", "handoff"]
    table: dict[str, dict[str, int]] = {}
    sent_ok: dict[str, list[int]] = {}  # group -> [answers sent, of which correct and faithful]
    for r, action, _ in decided:
        group = group_of(r.item)
        table.setdefault(group, dict.fromkeys(actions, 0))[action] += 1
        if action in ("answer", "partial"):
            counts = sent_ok.setdefault(group, [0, 0])
            counts[0] += 1
            counts[1] += int(r.label == 1)
    answered = [r for r, a, _ in decided if a in ("answer", "partial")]  # text was sent
    judged = [r for r in answered if r.judge is not None]
    faithful = [bool(r.judge["faithful"]) for r in judged if r.judge]
    # completeness is only expected of full answers (a partial one hands the rest to a human)
    correct = [bool(r.judge["correct"]) for r in judged if r.judge and not r.partial]
    facts = [
        f
        for r in judged
        if r.judge and r.item["kind"] == "answerable"
        for f in r.judge["facts_present"]
    ]
    unanswerable = [r.item["kind"] == "unanswerable" for r, _, _ in decided]
    escalated = [a in ("escalate", "partial") for _, a, _ in decided]  # a human takes over
    abstained = [a in ("escalate", "partial", "clarify") for _, a, _ in decided]
    precision, recall = precision_recall(escalated, unanswerable)
    _, abstain_recall = precision_recall(abstained, unanswerable)
    n_answerable = sum(1 for r in records if r.item["kind"] == "answerable")
    good = sum(1 for r in judged if r.item["kind"] == "answerable" and r.label == 1)
    scored = [(c, r.label) for r, _, c in decided if r.could_answer and r.label is not None]
    probs = [c for c, _ in scored]
    labels = [int(y) for _, y in scored if y is not None]
    return {
        "n": len(records),
        "actions": dict(sorted(table.items())),
        "sent_correct": dict(sorted(sent_ok.items())),
        "answered": len(answered),
        "partial": sum(1 for _, a, _ in decided if a == "partial"),
        "wrong_sent": sum(1 for r in judged if r.label == 0),
        "faithfulness": sum(faithful) / len(faithful) if faithful else 0.0,
        "correctness": sum(correct) / len(correct) if correct else 0.0,
        "required_facts_recall": sum(facts) / len(facts) if facts else 0.0,
        "coverage_correct": good / n_answerable if n_answerable else 0.0,
        "escalation_precision": precision,
        "escalation_recall": recall,
        "abstention_recall": abstain_recall,
        "calibration": {
            "n": len(probs),
            "positives": sum(labels),
            "ece": expected_calibration_error(probs, labels),
            "brier": brier_score(probs, labels),
            "bins": [b.__dict__ for b in reliability_bins(probs, labels)],
        },
        "wrong_answers": [
            {
                "id": r.item["id"],
                "question": r.item["question"],
                "answer": r.answer["answer"] if r.answer else None,
                "judge": r.judge,
            }
            for r in judged
            if r.label == 0
        ],
        "unanswerable_answered": [
            r.item["id"]
            for r, a, _ in decided
            if a == "answer" and r.item["kind"] == "unanswerable"
        ],
    }
