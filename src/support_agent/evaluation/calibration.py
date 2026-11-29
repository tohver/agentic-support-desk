"""Fitting and checking the confidence model; choosing thresholds. Pure functions (numpy).

The logistic regression is fitted with Newton's method and an L2 penalty on standardised
features: with ~50 labelled answers a small, well-understood model is the right size, and it
keeps scikit-learn out of the runtime dependencies.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.float64]


@dataclass(frozen=True)
class LogisticFit:
    mean: list[float]
    scale: list[float]
    coef: list[float]
    intercept: float
    iterations: int

    def predict(self, x: Sequence[Sequence[float]]) -> list[float]:
        z = (np.asarray(x, dtype=float) - self.mean) / self.scale @ np.asarray(self.coef)
        return [float(p) for p in 1.0 / (1.0 + np.exp(-(z + self.intercept)))]


def fit_logistic(
    x: Sequence[Sequence[float]],
    y: Sequence[int],
    l2: float = 1.0,
    max_iter: int = 100,
    nonnegative: bool = False,
) -> LogisticFit:
    """Maximum a-posteriori logistic regression (L2 on the weights, not on the intercept).

    `nonnegative`: every feature may only raise the prediction. A feature that gets a negative
    weight is dropped (weight fixed at 0) and the model is refitted, most negative first. With
    few negative examples this keeps noise from flipping a signal's meaning.
    """
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    if xa.ndim != 2 or len(xa) != len(ya) or len(xa) == 0:
        raise ValueError("x must be a non-empty 2-d array with one row per label")
    mean = xa.mean(axis=0)
    scale = xa.std(axis=0)
    scale[scale == 0] = 1.0  # a constant feature gets weight ~0 from the penalty
    xs = np.hstack([np.ones((len(xa), 1)), (xa - mean) / scale])
    active = list(range(xs.shape[1]))
    while True:
        w_active, it = _newton(xs[:, active], ya, l2, max_iter)
        w = np.zeros(xs.shape[1])
        w[active] = w_active
        negative = [i for i in active[1:] if w[i] < 0]
        if not nonnegative or not negative:
            break
        active.remove(min(negative, key=lambda i: w[i]))
    return LogisticFit(
        mean=[float(v) for v in mean],
        scale=[float(v) for v in scale],
        coef=[float(v) for v in w[1:]],
        intercept=float(w[0]),
        iterations=it,
    )


def _newton(xs: np.ndarray, ya: np.ndarray, l2: float, max_iter: int) -> tuple[np.ndarray, int]:
    """Newton's method for penalised logistic regression; column 0 is the intercept."""
    w = np.zeros(xs.shape[1])
    penalty = np.full(xs.shape[1], l2)
    penalty[0] = 0.0
    it = 0
    for it in range(1, max_iter + 1):  # noqa: B007 (reported)
        p = 1.0 / (1.0 + np.exp(-(xs @ w)))
        grad = xs.T @ (p - ya) + penalty * w
        hess = (xs * (p * (1 - p))[:, None]).T @ xs + np.diag(penalty) + 1e-9 * np.eye(len(w))
        step = np.linalg.solve(hess, grad)
        w -= step
        if float(np.max(np.abs(step))) < 1e-8:
            break
    return w, it


@dataclass(frozen=True)
class ReliabilityBin:
    lo: float
    hi: float
    count: int
    mean_confidence: float
    accuracy: float


def reliability_bins(
    probs: Sequence[float], labels: Sequence[int], bins: int = 10
) -> list[ReliabilityBin]:
    """Equal-width bins over [0, 1]; empty bins are omitted."""
    out = []
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, p in enumerate(probs) if lo <= p < hi or (b == bins - 1 and p == 1.0)]
        if idx:
            out.append(
                ReliabilityBin(
                    lo=lo,
                    hi=hi,
                    count=len(idx),
                    mean_confidence=sum(probs[i] for i in idx) / len(idx),
                    accuracy=sum(labels[i] for i in idx) / len(idx),
                )
            )
    return out


def expected_calibration_error(
    probs: Sequence[float], labels: Sequence[int], bins: int = 10
) -> float:
    n = len(probs)
    if n == 0:
        return 0.0
    return sum(
        b.count / n * abs(b.accuracy - b.mean_confidence)
        for b in reliability_bins(probs, labels, bins)
    )


def brier_score(probs: Sequence[float], labels: Sequence[int]) -> float:
    return sum((p - y) ** 2 for p, y in zip(probs, labels, strict=True)) / max(len(probs), 1)


def threshold_blocking(scores: Sequence[float], target: float, margin: float = 1e-4) -> float:
    """Smallest threshold that puts at least `target` of `scores` strictly below it.

    Used for the answer threshold: `scores` are the confidences of answers judged wrong, and
    `target` is the share of them that must be escalated instead of sent.
    """
    if not scores:
        return 0.0
    need = math.ceil(target * len(scores))
    if need == 0:
        return 0.0
    return min(1.0, sorted(scores)[need - 1] + margin)


def threshold_keeping(scores: Sequence[float], target: float, margin: float = 1e-4) -> float:
    """Largest threshold that keeps at least `target` of `scores` at or above it.

    Used for the evidence gate: `scores` are top re-rank scores of answerable questions.
    """
    if not scores:
        return 0.0
    allowed_below = math.floor((1 - target) * len(scores) + 1e-9)
    ordered = sorted(scores)
    return max(0.0, ordered[allowed_below] - margin)


@dataclass(frozen=True)
class ThresholdCost:
    threshold: float
    wrong_sent: int  # wrong answers with confidence >= threshold (sent to the customer)
    correct_escalated: int  # correct answers with confidence < threshold (a needless hand-off)
    cost: float


def threshold_min_cost(
    probs: Sequence[float], labels: Sequence[int], wrong_cost: float, margin: float = 1e-4
) -> tuple[ThresholdCost, list[ThresholdCost]]:
    """Answer threshold with the lowest cost: wrong_cost x wrong sent + 1 x correct escalated.

    Candidates are 0 and each confidence + `margin` (just above it, so that answer is blocked);
    ties go to the lowest threshold. Returns the best point and the whole curve.
    """
    if len(probs) != len(labels):
        raise ValueError("probs and labels differ in length")
    candidates = sorted({0.0, *(min(1.0, round(p + margin, 4)) for p in probs)})
    curve = []
    for t in candidates:
        wrong = sum(1 for p, y in zip(probs, labels, strict=True) if y == 0 and p >= t)
        lost = sum(1 for p, y in zip(probs, labels, strict=True) if y == 1 and p < t)
        curve.append(ThresholdCost(t, wrong, lost, wrong_cost * wrong + lost))
    best = curve[0]
    for point in curve[1:]:
        if point.cost < best.cost - 1e-12:
            best = point
    return best, curve


def best_threshold(
    candidates: Sequence[float], score: Callable[[float], float]
) -> tuple[float, float]:
    """Highest score; ties go to the lowest threshold. Returns (threshold, score)."""
    best_t, best_s = candidates[0], score(candidates[0])
    for t in candidates[1:]:
        s = score(t)
        if s > best_s + 1e-12:
            best_t, best_s = t, s
    return best_t, best_s


def bootstrap_ci(
    values: Sequence[float], n: int = 2000, seed: int = 0, alpha: float = 0.05
) -> tuple[float, float]:
    """Percentile bootstrap interval of the mean (for small evaluation sets)."""
    if not values:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=float)
    means = rng.choice(arr, size=(n, len(arr)), replace=True).mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def precision_recall(predicted: Sequence[bool], actual: Sequence[bool]) -> tuple[float, float]:
    tp = sum(p and a for p, a in zip(predicted, actual, strict=True))
    fp = sum(p and not a for p, a in zip(predicted, actual, strict=True))
    fn = sum(a and not p for p, a in zip(predicted, actual, strict=True))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return precision, recall


def as_array(values: Sequence[float]) -> Array:
    return np.asarray(values, dtype=float)
