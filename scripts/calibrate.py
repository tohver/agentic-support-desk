"""Fit the confidence model and choose every graph threshold on the calibration split.

Reads the latest recorded runs (reports/runs/answers_*.jsonl, routing_*.jsonl; written by
scripts/eval.py) and writes config/calibration.json. No model calls: re-running is free and
deterministic. The test split is never used here; scripts/eval.py --reuse reports on it.

Thresholds:
* evidence_min_score: the largest top re-rank score that still lets through --evidence-keep
  (default 98 %) of the answerable calibration questions. Below it no answer is generated.
* answer_min_confidence: the threshold with the lowest cost on the calibrated answers that pass
  the evidence gate, where a wrong answer sent costs --wrong-cost (default 5) needless
  escalations (ADR-004). The first rule ("block 95 % of the wrong answers") is still computed and
  recorded for comparison: with three wrong answers it was set by a single point.
* classifier_min_confidence: the value with the best route accuracy on the calibration tickets
  (ties: the lowest value).

Usage:
    uv run python scripts/calibrate.py [--wrong-cost 5] [--evidence-keep 0.98] [--l2 1.0]
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from support_agent.config import PROJECT_ROOT, get_settings
from support_agent.evaluation.answers import AnswerRecord
from support_agent.evaluation.calibration import (
    expected_calibration_error,
    fit_logistic,
    threshold_blocking,
    threshold_keeping,
    threshold_min_cost,
)
from support_agent.evaluation.routing import RoutingRecord, choose_classifier_threshold
from support_agent.graph.deps import model_identity
from support_agent.rag.confidence import FEATURES, Calibration
from support_agent.rag.rerank import build_reranker_with_fallback

RUNS = PROJECT_ROOT / "reports" / "runs"


def latest(suite: str) -> Path:
    # dated runs only (resumable partial files hold a subset and are named after the models)
    runs = sorted(r for r in RUNS.glob(f"{suite}_20*.jsonl") if ".partial" not in r.name)
    if not runs:
        raise SystemExit(f"no {suite} run in {RUNS}: run scripts/eval.py --suite {suite} first")
    return runs[-1]


def load(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def main(wrong_cost: float, evidence_keep: float, l2: float) -> int:
    settings = get_settings()
    answers_path, routing_path = latest("answers"), latest("routing")
    answers = [AnswerRecord.from_json(r) for r in load(answers_path)]
    routing = [RoutingRecord.from_json(r) for r in load(routing_path)]
    fit_rows = [a for a in answers if a.item["split"] == "calibration"]
    fit_routing = [r for r in routing if r.item["split"] == "calibration"]

    # 1. confidence model on the answers production would score
    scored = [a for a in fit_rows if a.could_answer and a.label is not None]
    x = [a.features().vector() for a in scored]
    y = [int(a.label or 0) for a in scored]
    positives = sum(y)
    print(
        f"confidence model: {len(scored)} scored answers, {positives} correct, "
        f"{len(y) - positives} wrong"
    )
    if positives == 0 or positives == len(y):
        raise SystemExit("need both correct and wrong answers to fit the model")
    # Each signal may only raise confidence (see fit_logistic): with a handful of wrong answers
    # an unconstrained fit can give a signal the opposite meaning.
    fit = fit_logistic(x, y, l2=l2, nonnegative=True)
    dropped = [f for f, c in zip(FEATURES, fit.coef, strict=True) if c == 0.0]
    probs = fit.predict(x)
    print(
        "  coefficients (standardised):",
        {f: round(c, 3) for f, c in zip(FEATURES, fit.coef, strict=True)},
        f"intercept {fit.intercept:.3f}, {fit.iterations} Newton steps",
    )
    print(f"  in-sample ECE {expected_calibration_error(probs, y):.3f}; dropped (sign): {dropped}")
    for a, pr in zip(scored, probs, strict=True):
        if a.label == 0:
            f = a.features()
            print(
                f"  wrong {a.item['id']}: top {f.top_score:.3f} margin {f.margin:.3f} grounded "
                f"{f.groundedness:.2f} classifier {f.classifier_confidence:.2f} -> p {pr:.3f}"
            )

    # 2. evidence gate on answerable calibration questions
    answerable_scores = [a.top_score for a in fit_rows if a.item["kind"] == "answerable"]
    evidence = round(threshold_keeping(answerable_scores, evidence_keep), 4)
    unans = [a.top_score for a in fit_rows if a.item["kind"] == "unanswerable"]
    gated = sum(1 for s in unans if s < evidence)
    print(
        f"evidence gate {evidence}: keeps {sum(s >= evidence for s in answerable_scores)}/"
        f"{len(answerable_scores)} answerable, stops {gated}/{len(unans)} unanswerable early"
    )

    # 3. answer threshold: lowest cost on the answers that pass the evidence gate
    passed = [
        (p, label) for a, p, label in zip(scored, probs, y, strict=True) if a.top_score >= evidence
    ]
    best, cost_curve = threshold_min_cost(
        [p for p, _ in passed], [lb for _, lb in passed], wrong_cost
    )
    answer_t = best.threshold
    print(
        f"answer threshold {answer_t}: {best.wrong_sent} wrong answers sent, "
        f"{best.correct_escalated} correct ones escalated (cost {best.cost:g} at {wrong_cost:g}:1)"
    )
    # the first rule (ADR-004, first version), kept for comparison
    bad = [p for p, label in passed if label == 0]
    good = [p for p, label in passed if label == 1]
    block95 = round(threshold_blocking(bad, 0.95), 4)
    print(
        f"  (block-95% rule would give {block95}: escalates "
        f"{sum(p < block95 for p in good)}/{len(good)} correct answers)"
    )
    # the choice is the same for every wrong_cost in this range (robustness of the ratio)
    same = [
        k
        for k in (1, 2, 3, 5, 8, 10, 13, 14, 15, 20, 50)
        if threshold_min_cost([p for p, _ in passed], [lb for _, lb in passed], k)[0].threshold
        == answer_t
    ]
    print(f"  same threshold for wrong_cost in {same}")

    # 4. classifier threshold on the calibration tickets
    cls_t, acc, curve = choose_classifier_threshold(fit_routing, settings.max_turns_per_ticket)
    print(
        f"classifier threshold {cls_t}: route accuracy {acc:.3f} on {len(fit_routing)} "
        f"tickets; curve {[(t, round(a, 3)) for t, a in curve]}"
    )

    reranker = build_reranker_with_fallback(settings).name
    cal = Calibration(
        method="logistic",
        features=list(FEATURES),
        mean=fit.mean,
        scale=fit.scale,
        coef=fit.coef,
        intercept=fit.intercept,
        answer_min_confidence=answer_t,
        evidence_min_score=evidence,
        classifier_min_confidence=cls_t,
        fitted_at=datetime.now(UTC).isoformat(timespec="seconds"),
        fitted_on={
            "answers_run": answers_path.relative_to(PROJECT_ROOT).as_posix(),
            "routing_run": routing_path.relative_to(PROJECT_ROOT).as_posix(),
            "split": "calibration",
            "scored_answers": len(scored),
            "correct_answers": positives,
            "answerable_questions": len(answerable_scores),
            "routing_tickets": len(fit_routing),
            "l2": l2,
            "nonnegative": True,
            "dropped_features": dropped,
            "wrong_cost": wrong_cost,
            "answer_threshold_curve": [c.__dict__ for c in cost_curve],
            "models": model_identity(settings, reranker),
        },
        rationale={
            "answer_min_confidence": f"lowest cost on the {len(passed)} calibration answers "
            f"that pass the evidence gate, a wrong answer sent = {wrong_cost:g} needless "
            f"escalations: {best.wrong_sent} of {len(bad)} wrong sent, {best.correct_escalated} "
            f"of {len(good)} correct escalated; same choice for wrong_cost in {same}. The "
            f"block-95%-of-wrong rule would give {block95} (escalates "
            f"{sum(p < block95 for p in good)} correct answers)",
            "evidence_min_score": f"largest value that keeps >= {evidence_keep:.0%} of the "
            f"{len(answerable_scores)} answerable calibration questions (stops {gated}/"
            f"{len(unans)} unanswerable ones before the LLM call)",
            "classifier_min_confidence": f"best route accuracy ({acc:.3f}) on the "
            f"{len(fit_routing)} calibration tickets over 0.30-0.95 (ties: lowest)",
        },
    )
    out = settings.calibration_file or PROJECT_ROOT / "config" / "calibration.json"
    cal.save(out)
    print(
        f"wrote {out.relative_to(PROJECT_ROOT)}; next: scripts/eval.py --suite answers --reuse"
        " and --suite routing --reuse for the test-split report"
    )
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--wrong-cost", type=float, default=5.0)
    p.add_argument("--evidence-keep", type=float, default=0.98)
    p.add_argument("--l2", type=float, default=1.0)
    a = p.parse_args()
    sys.exit(main(a.wrong_cost, a.evidence_keep, a.l2))
