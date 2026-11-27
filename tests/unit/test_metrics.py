"""Ranking metrics."""

from __future__ import annotations

import pytest

from support_agent.evaluation.metrics import (
    mean,
    ndcg_at_k,
    percentile,
    recall_at_k,
    reciprocal_rank,
)

REL = {"a": 2, "b": 1}


def test_recall_at_k() -> None:
    assert recall_at_k(["x", "b", "a"], REL, 1) == 0.0
    assert recall_at_k(["x", "b", "a"], REL, 2) == 1.0


def test_reciprocal_rank() -> None:
    assert reciprocal_rank(["x", "y", "a"], REL) == pytest.approx(1 / 3)
    assert reciprocal_rank(["x"], REL) == 0.0
    assert reciprocal_rank(["x", "a"], REL, k=1) == 0.0


def test_ndcg_perfect_and_partial() -> None:
    assert ndcg_at_k(["a", "b", "x"], REL) == pytest.approx(1.0)
    assert 0 < ndcg_at_k(["b", "a"], REL) < 1
    assert ndcg_at_k(["x"], REL) == 0.0
    assert ndcg_at_k(["a"], {}) == 0.0


def test_percentile_and_mean() -> None:
    assert percentile([1, 2, 3, 4], 50) == pytest.approx(2.5)
    assert percentile([5], 95) == 5
    assert percentile([], 50) == 0.0
    assert mean([1, 2, 3]) == 2
