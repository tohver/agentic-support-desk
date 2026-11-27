"""Pure RAG helpers: chunking, fusion, ordering, vector compaction, cache."""

from __future__ import annotations

import pytest

from support_agent.rag.chunking import chunk_markdown, count_tokens
from support_agent.rag.fusion import lost_in_the_middle_order, reciprocal_rank_fusion
from support_agent.rag.retrieval import _LRU, compact_vector, normalise_query

ARTICLE = """# Freezing your membership

You can pause your membership.

## How freezing works

Members can freeze their membership for a minimum of 7 days. During a freeze the account status is
paused: club access and class bookings are disabled, and existing bookings in the freeze period are
cancelled without fees. A freeze can be requested in the app or through support.

## Cost

A freeze costs 4.00 EUR per started month.

## Allowance

### Basic

Basic members have 30 freeze days per year, which they can split into several freezes of at least
seven days each, as long as the total stays within the yearly allowance.
"""


def test_chunks_follow_headings_and_keep_paths() -> None:
    title, chunks = chunk_markdown(ARTICLE, min_tokens=20)
    assert title == "Freezing your membership"
    paths = [c.section_path for c in chunks]
    assert paths[0] == "How freezing works"  # short intro merged forward
    assert "Allowance > Basic" in paths[-1]
    assert all(c.parent_text.startswith("# Freezing") for c in chunks)
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))


def test_short_sections_are_merged_with_combined_path() -> None:
    _, chunks = chunk_markdown(ARTICLE, min_tokens=30)
    cost = next(c for c in chunks if "4.00 EUR" in c.text)
    assert "Cost" in cost.section_path
    assert "+" in cost.section_path  # merged with the next heading


def test_long_sections_split_with_overlap() -> None:
    body = " ".join(f"Sentence number {i} explains a rule about bookings." for i in range(120))
    _, chunks = chunk_markdown(f"# T\n\n## Long\n\n{body}", max_tokens=120, parent_max_tokens=50)
    assert len(chunks) > 3
    assert all(c.token_count <= 125 for c in chunks)
    # overlap: the last sentence of a chunk reappears at the start of the next
    last_sentence = chunks[0].text.split("\n")[-1]
    assert last_sentence in chunks[1].text
    assert chunks[0].parent_text == chunks[0].parent_text.strip()
    assert count_tokens(chunks[0].parent_text) > 120  # section parent, not the whole article


def test_content_hash_changes_with_text() -> None:
    _, a = chunk_markdown(ARTICLE, min_tokens=20)
    _, b = chunk_markdown(ARTICLE.replace("30 freeze days", "31 freeze days"), min_tokens=20)
    assert [x.content_hash for x in a] != [x.content_hash for x in b]
    assert a[0].content_hash == b[0].content_hash  # unchanged sections keep their hash
    assert a[-1].content_hash != b[-1].content_hash


def test_rrf_formula_and_order() -> None:
    fused = dict(reciprocal_rank_fusion([["a", "b", "c"], ["c", "a"]], k=60))
    assert fused["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert fused["c"] == pytest.approx(1 / 63 + 1 / 61)
    assert list(fused)[:2] == ["a", "c"]


def test_rrf_single_list_keeps_order_and_ties_are_deterministic() -> None:
    assert [k for k, _ in reciprocal_rank_fusion([["x", "y", "z"]])] == ["x", "y", "z"]
    ties = reciprocal_rank_fusion([["a", "b"], ["b", "a"]])
    assert [k for k, _ in ties] == ["a", "b"]


def test_lost_in_the_middle_puts_best_first_and_second_last() -> None:
    assert lost_in_the_middle_order([1, 2, 3, 4, 5]) == [1, 3, 5, 4, 2]
    assert lost_in_the_middle_order([]) == []


def test_compact_vector_keeps_halfvec_precision() -> None:
    v = [0.0123456789, -0.987654321, 1e-7]
    c = compact_vector(v)
    assert c == [0.01235, -0.9877, 1e-07]
    assert all(abs(a - b) < 1e-4 for a, b in zip(v, c, strict=True))


def test_lru_evicts_and_tracks_hits() -> None:
    cache: _LRU[str, int] = _LRU(size=2)
    cache.put("a", 1)
    cache.put("b", 2)
    assert cache.get("a") == 1
    cache.put("c", 3)  # evicts b (least recently used)
    assert cache.get("b") is None
    assert cache.hit_rate == 0.5


def test_normalise_query() -> None:
    assert normalise_query("  Reset   My PASSWORD ") == "reset my password"
