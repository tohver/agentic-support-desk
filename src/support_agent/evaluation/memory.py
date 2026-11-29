"""Choosing the memory dedup threshold on labelled summary pairs (data/eval/memory_pairs.jsonl).

A pair is a duplicate if one memory can stand for both tickets (same need, same outcome, same
club or class where that matters). The score is computed as the store computes it when a new
summary is written: cosine of the new summary's *query* embedding and the stored summary's
*document* embedding.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class ThresholdPoint:
    threshold: float
    precision: float
    recall: float
    f1: float


def point(scores: Sequence[float], labels: Sequence[bool], threshold: float) -> ThresholdPoint:
    predicted = [s >= threshold for s in scores]
    tp = sum(p and y for p, y in zip(predicted, labels, strict=True))
    fp = sum(p and not y for p, y in zip(predicted, labels, strict=True))
    fn = sum(y and not p for p, y in zip(predicted, labels, strict=True))
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return ThresholdPoint(round(threshold, 4), precision, recall, f1)


def threshold_for_recall(
    scores: Sequence[float],
    labels: Sequence[bool],
    target: float,
    grid: Sequence[float] | None = None,
) -> ThresholdPoint:
    """Highest threshold that still lets through `target` of the true duplicates (pre-filter)."""
    grid = grid or [round(0.30 + i / 100, 2) for i in range(70)]
    best = point(scores, labels, grid[0])
    for t in grid:
        p = point(scores, labels, t)
        if p.recall >= target:
            best = p
    return best


def choose_dedup_threshold(
    scores: Sequence[float], labels: Sequence[bool], grid: Sequence[float] | None = None
) -> tuple[ThresholdPoint, list[ThresholdPoint]]:
    """Best F1; ties go to the HIGHER threshold (a wrong merge loses a memory, a missed merge
    only keeps two similar ones)."""
    grid = grid or [round(0.50 + i / 100, 2) for i in range(50)]
    curve = [point(scores, labels, t) for t in grid]
    best = curve[0]
    for p in curve[1:]:
        if p.f1 >= best.f1 - 1e-12:
            best = p
    return best, curve
