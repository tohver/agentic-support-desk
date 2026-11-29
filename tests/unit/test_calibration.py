"""Groundedness bookkeeping, the confidence model, and the threshold/metric helpers."""

from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np
import pytest

from support_agent.evaluation.calibration import (
    best_threshold,
    bootstrap_ci,
    brier_score,
    expected_calibration_error,
    fit_logistic,
    precision_recall,
    reliability_bins,
    threshold_blocking,
    threshold_keeping,
    threshold_min_cost,
)
from support_agent.rag.confidence import (
    FEATURES,
    Calibration,
    ConfidenceFeatures,
    load_calibration,
    logit,
)
from support_agent.rag.grounding import (
    GroundingCheck,
    SentenceVerdict,
    grounding_result,
    split_sentences,
)

# ------------------------------------------------------------------------------ groundedness


def test_split_sentences_handles_bullets_and_decimals() -> None:
    text = "Hi Anna! The fee is 4.00 EUR per month.\n- Freeze in the app.\n2. Pick a date."
    assert split_sentences(text) == [
        "Hi Anna!",
        "The fee is 4.00 EUR per month.",
        "Freeze in the app.",
        "Pick a date.",
    ]


def test_missing_verdicts_count_as_unsupported() -> None:
    sentences = ["A.", "B.", "C.", "D."]
    check = GroundingCheck(
        verdicts=[
            SentenceVerdict(n=1, supported=True),
            SentenceVerdict(n=2, supported=False, issue="invented fee"),
            SentenceVerdict(n=4, supported=True),
        ]
    )
    result = grounding_result(sentences, check)
    assert result.share == pytest.approx(0.5)
    assert result.unsupported == ["B. -> invented fee", "C. -> no verdict"]


# ------------------------------------------------------------------------------ confidence


def _features(**kw: float) -> ConfidenceFeatures:
    base = {"top_score": 0.9, "margin": 0.2, "groundedness": 1.0, "classifier_confidence": 0.8}
    return ConfidenceFeatures(**(base | kw))


def test_logit_is_clipped() -> None:
    assert logit(0.5) == 0.0
    assert math.isfinite(logit(0.0))
    assert math.isfinite(logit(1.0))
    assert logit(0.0) == pytest.approx(-logit(1.0))


def test_provisional_confidence_is_top_score_times_groundedness() -> None:
    cal = Calibration.provisional()
    assert cal.confidence(_features(top_score=0.8, groundedness=0.5)) == pytest.approx(0.4)


def test_logistic_confidence_matches_formula() -> None:
    cal = Calibration(
        method="logistic",
        mean=[0.0, 0.0, 0.5, 0.5],
        scale=[2.0, 1.0, 0.5, 1.0],
        coef=[1.0, 0.0, 2.0, 0.0],
        intercept=-0.5,
        answer_min_confidence=0.5,
        evidence_min_score=0.01,
        classifier_min_confidence=0.6,
    )
    f = _features(top_score=0.5, groundedness=1.0)  # logit 0 -> z = -0.5 + 0 + 2 * 1
    assert cal.confidence(f) == pytest.approx(1 / (1 + math.exp(-1.5)), abs=1e-4)
    assert cal.confidence(_features(groundedness=0.0)) < cal.confidence(f)


def test_calibration_file_round_trip_and_overrides(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "calibration.json"
    original = Calibration(
        method="logistic",
        mean=[0.0] * 4,
        scale=[1.0] * 4,
        coef=[0.1, 0.2, 0.3, 0.4],
        answer_min_confidence=0.7,
        evidence_min_score=0.01,
        classifier_min_confidence=0.55,
        fitted_on={"models": {"large": "gpt-5.5"}},
    )
    original.save(path)
    with caplog.at_level(logging.WARNING):
        loaded = load_calibration(path, {"large": "gpt-6"})
    assert loaded == original
    assert "re-run scripts/calibrate.py" in caplog.text
    overridden = loaded.with_overrides(evidence_min_score=0.3, answer_min_confidence=None)
    assert overridden.evidence_min_score == 0.3
    assert overridden.answer_min_confidence == 0.7
    assert overridden.rationale["evidence_min_score"] == "overridden by environment"


def test_missing_calibration_file_falls_back(tmp_path: Path) -> None:
    assert load_calibration(tmp_path / "missing.json").method == "provisional"


def test_wrong_number_of_coefficients_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    Calibration(
        method="logistic",
        coef=[1.0],
        mean=[0.0],
        scale=[1.0],
        answer_min_confidence=0.5,
        evidence_min_score=0.1,
        classifier_min_confidence=0.5,
    ).save(path)
    with pytest.raises(ValueError, match=f"expected {len(FEATURES)} coefficients"):
        load_calibration(path)


# ------------------------------------------------------------------------------ fitting


def test_fit_logistic_recovers_known_coefficients() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4000, 2))
    p = 1 / (1 + np.exp(-(0.5 + 2.0 * x[:, 0] - 1.0 * x[:, 1])))
    y = (rng.random(4000) < p).astype(int)
    fit = fit_logistic(x.tolist(), y.tolist(), l2=0.0)
    # coefficients are on standardised features; x has unit variance, so they are comparable
    assert fit.coef[0] == pytest.approx(2.0, abs=0.2)
    assert fit.coef[1] == pytest.approx(-1.0, abs=0.15)
    assert fit.intercept == pytest.approx(0.5, abs=0.15)


def test_fit_logistic_handles_separable_data_with_penalty() -> None:
    x = [[0.0], [0.1], [0.9], [1.0]]
    fit = fit_logistic(x, [0, 0, 1, 1], l2=1.0)
    low, high = fit.predict([[0.0], [1.0]])
    assert 0.0 < low < 0.5 < high < 1.0  # finite weights thanks to the penalty


def test_nonnegative_fit_drops_a_feature_with_the_wrong_sign() -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(size=(2000, 2))
    p = 1 / (1 + np.exp(-(1.5 * x[:, 0] - 1.0 * x[:, 1])))
    y = (rng.random(2000) < p).astype(int)
    free = fit_logistic(x.tolist(), y.tolist())
    constrained = fit_logistic(x.tolist(), y.tolist(), nonnegative=True)
    assert free.coef[1] < 0
    assert constrained.coef[1] == 0.0
    assert constrained.coef[0] > 0


def test_threshold_min_cost_weighs_wrong_answers_against_escalations() -> None:
    probs = [0.60, 0.70, 0.80, 0.90, 0.95, 0.96, 0.97]
    labels = [1, 0, 1, 1, 0, 1, 1]  # wrong answers at 0.70 and 0.95
    best, curve = threshold_min_cost(probs, labels, wrong_cost=5)
    # 0.7001 blocks the first wrong answer and one correct one (cost 1 + 5 for the other wrong);
    # 0.9501 blocks both but escalates three correct answers (cost 3)
    assert best.threshold == pytest.approx(0.9501)
    assert (best.wrong_sent, best.correct_escalated) == (0, 3)
    cheap = threshold_min_cost(probs, labels, wrong_cost=2)[0]
    assert cheap.threshold == pytest.approx(0.7001)  # 2 + 1 = 3, a tie: the lower threshold
    assert curve[0].threshold == 0.0
    assert curve[0].cost == 10


def test_constant_feature_gets_no_weight() -> None:
    fit = fit_logistic([[1.0, 0.0], [1.0, 1.0], [1.0, 0.2], [1.0, 0.9]], [0, 1, 0, 1])
    assert fit.coef[0] == pytest.approx(0.0, abs=1e-9)


# ------------------------------------------------------------------------------ metrics


def test_ece_and_reliability_bins() -> None:
    probs = [0.1, 0.1, 0.9, 0.9]
    labels = [0, 0, 1, 0]
    bins = reliability_bins(probs, labels, bins=10)
    assert [(b.count, b.accuracy) for b in bins] == [(2, 0.0), (2, 0.5)]
    # |0 - 0.1| * 0.5 + |0.5 - 0.9| * 0.5
    assert expected_calibration_error(probs, labels) == pytest.approx(0.25)
    assert brier_score([1.0, 0.0], [1, 1]) == pytest.approx(0.5)


def test_threshold_blocking_blocks_the_target_share() -> None:
    bad = [0.1, 0.2, 0.3, 0.8]
    t = threshold_blocking(bad, 0.75)  # block 3 of 4
    assert sum(s < t for s in bad) == 3
    assert threshold_blocking(bad, 1.0) > 0.8
    assert threshold_blocking([], 0.95) == 0.0


def test_threshold_keeping_keeps_the_target_share() -> None:
    scores = [0.001, 0.5, 0.6, 0.7, 0.8, 0.9, 0.91, 0.92, 0.93, 0.94]
    t = threshold_keeping(scores, 0.9)  # may drop 1 of 10
    assert sum(s >= t for s in scores) == 9
    assert threshold_keeping(scores, 1.0) <= 0.001


def test_best_threshold_prefers_lowest_on_ties() -> None:
    assert best_threshold([0.3, 0.4, 0.5], lambda t: 1.0 if t >= 0.4 else 0.5) == (0.4, 1.0)


def test_precision_recall_and_bootstrap() -> None:
    assert precision_recall([True, True, False], [True, False, True]) == (0.5, 0.5)
    lo, hi = bootstrap_ci([1.0] * 9 + [0.0], n=500)
    assert 0.6 <= lo <= 0.9 <= hi <= 1.0
