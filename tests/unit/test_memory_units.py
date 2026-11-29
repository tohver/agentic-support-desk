"""Pure parts of long-term memory: dedup thresholds, the duplicate check's output, masking."""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.runnables import RunnableLambda

from support_agent.evaluation.memory import choose_dedup_threshold, point, threshold_for_recall
from support_agent.memory.consolidation import (
    SameMemory,
    TicketMemory,
    confirm_duplicates,
    extract_memory,
    transcript_text,
)


def test_point_counts_precision_and_recall() -> None:
    p = point([0.9, 0.8, 0.4, 0.7], [True, False, True, True], 0.75)
    assert p.precision == pytest.approx(0.5)
    assert p.recall == pytest.approx(1 / 3)


def test_prefilter_keeps_the_target_share_of_duplicates() -> None:
    scores = [0.50, 0.55, 0.60, 0.65, 0.40]
    labels = [True, True, True, True, False]
    assert threshold_for_recall(scores, labels, 1.0).threshold == 0.50
    assert threshold_for_recall(scores, labels, 0.75).threshold == 0.55


def test_dedup_threshold_ties_go_to_the_higher_value() -> None:
    scores = [0.9, 0.8, 0.3]
    labels = [True, True, False]
    best, _ = choose_dedup_threshold(scores, labels, grid=[0.4, 0.5, 0.6])
    assert best.threshold == 0.6  # every value separates perfectly: prefer fewer merges
    assert best.f1 == 1.0


async def test_duplicate_numbers_are_mapped_and_out_of_range_ignored() -> None:
    model = RunnableLambda(lambda _: SameMemory(duplicates=[2, 2, 7, 0]))
    assert await confirm_duplicates(model, "new", ["a", "b", "c"]) == [1]


async def test_extraction_output_is_masked_again() -> None:
    def fake(_: Any) -> TicketMemory:
        return TicketMemory(summary=" Mail anna@example.com about it. ")

    memory = await extract_memory(RunnableLambda(fake), "customer: hi")
    assert memory.summary == "Mail [EMAIL] about it."


def test_transcript_is_masked_and_keeps_the_newest_part() -> None:
    lines = [("customer", "call me on +49 170 1234567"), ("agent", "x" * 50)]
    text = transcript_text(lines, max_chars=60)
    assert "1234567" not in text
    assert text.endswith("x" * 50)
    assert len(text) == 60
