"""Pure RAG helpers: chunking, fusion, ordering, vector compaction, cache."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from support_agent.rag.chunking import ChunkDraft, chunk_markdown, count_tokens
from support_agent.rag.fusion import lost_in_the_middle_order, reciprocal_rank_fusion
from support_agent.rag.ingest import (
    CONTEXT_VERSION,
    CachedLLMContextualizer,
    ChunkContext,
    format_context,
    stored_hash,
)
from support_agent.rag.query import needs_rewrite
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


def _draft() -> ChunkDraft:
    _, drafts = chunk_markdown("# Guest passes\n\n## Rules\n\nPlus members get two guest passes.")
    return drafts[0]


def test_context_includes_customer_questions() -> None:
    text = format_context(" Guest pass rules. ", ["Can I bring a friend?", " ", "Who can come?"])
    assert text == "Guest pass rules. Customers ask: Can I bring a friend? Who can come?"
    assert format_context("Only context.", []) == "Only context."


async def test_contextualizer_cache_is_versioned(tmp_path: Path) -> None:
    calls: list[str] = []

    class Model:
        async def ainvoke(self, prompt: str) -> ChunkContext:
            calls.append(prompt)
            return ChunkContext(context="About guests.", questions=["Can I bring a friend?"])

    cache = tmp_path / "contexts.jsonl"
    # an entry of the old recipe (no "v") for an unrelated key is dropped on save
    cache.write_text('{"key": "old", "context": "stale"}\n', encoding="utf-8")
    ctx = CachedLLMContextualizer(Model, cache)
    draft = _draft()
    assert (
        await ctx("Guest passes", "doc", draft)
        == "About guests. Customers ask: Can I bring a friend?"
    )
    ctx.save()
    rows = [json.loads(line) for line in cache.read_text(encoding="utf-8").splitlines()]
    assert [r["v"] for r in rows] == [CONTEXT_VERSION]
    again = CachedLLMContextualizer(Model, cache)
    assert await again("Guest passes", "doc", draft) == rows[0]["context"]
    assert len(calls) == 1
    assert again.hits == 1


def test_header_recipe_changes_the_stored_hash(monkeypatch: pytest.MonkeyPatch) -> None:
    draft = _draft()
    before = stored_hash("Guest passes", draft)
    monkeypatch.setattr("support_agent.rag.ingest.CONTEXT_VERSION", CONTEXT_VERSION + 1)
    assert stored_hash("Guest passes", draft) != before


def test_long_messages_are_condensed() -> None:
    short = "Can I bring a guest?"
    chatty = "Hi there, my buddy wants to come and work out with me this weekend, is that okay?"
    assert not needs_rewrite([], "en", "en", short)
    assert needs_rewrite([], "en", "en", chatty)
    assert needs_rewrite([], "de", "en", short)
    assert needs_rewrite([("customer", "hi")], "en", "en", short)
