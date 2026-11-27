"""Rank fusion and context assembly helpers (pure functions)."""

from __future__ import annotations

from collections.abc import Hashable, Sequence


def reciprocal_rank_fusion[K: Hashable](
    rankings: Sequence[Sequence[K]], k: int = 60
) -> list[tuple[K, float]]:
    """score(d) = Σ 1 / (k + rank_i(d)), ranks starting at 1. Returns ids by descending score.

    Ties are broken by the best single rank, then by first appearance, so the output is
    deterministic.
    """
    scores: dict[K, float] = {}
    best: dict[K, int] = {}
    first_seen: dict[K, int] = {}
    order = 0
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
            best[item] = min(best.get(item, rank), rank)
            if item not in first_seen:
                first_seen[item] = order
                order += 1
    return sorted(scores.items(), key=lambda kv: (-kv[1], best[kv[0]], first_seen[kv[0]]))


def lost_in_the_middle_order[T](items: Sequence[T]) -> list[T]:
    """Strongest evidence first and last: [1, 3, 5, ..., 6, 4, 2] for input ranked 1..n."""
    front = list(items[0::2])
    back = list(items[1::2])
    return front + back[::-1]
