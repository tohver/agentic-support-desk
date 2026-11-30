"""Prompt-cache breakpoints (Claude) and the semantic answer cache."""

from __future__ import annotations

import time

from langchain_core.messages import HumanMessage, SystemMessage

from support_agent.config import ModelProfile, Settings, Tier
from support_agent.llm import cache_tail_kwargs, chat_model, mark_prompt_cache
from support_agent.rag.answer_cache import NAME, AnswerCache, cacheable_text

EPHEMERAL = {"type": "ephemeral"}


def _settings(**kw: object) -> Settings:
    base: dict[str, object] = {"model_profile": ModelProfile.ANTHROPIC, "anthropic_api_key": "k"}
    return Settings(_env_file=None, **(base | kw))  # type: ignore[call-arg]


# ------------------------------------------------------------------------------ prompt cache


def test_breakpoint_on_static_system_block_only() -> None:
    payload = {
        "system": [{"type": "text", "text": "static"}, {"type": "text", "text": "per request"}],
        "messages": [{"role": "user", "content": "hi"}],
    }
    mark_prompt_cache(payload, tail=False)
    assert payload["system"][0]["cache_control"] == EPHEMERAL
    assert "cache_control" not in payload["system"][1]
    assert payload["messages"][0]["content"] == "hi"  # no tail breakpoint


def test_tail_breakpoint_on_last_message_block() -> None:
    payload = {
        "system": "static",
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "1"}]},
        ],
    }
    mark_prompt_cache(payload, tail=True)
    assert payload["system"] == [{"type": "text", "text": "static", "cache_control": EPHEMERAL}]
    assert payload["messages"][-1]["content"][-1]["cache_control"] == EPHEMERAL
    assert payload["messages"][0]["content"] == "hi"


def test_claude_request_payload_has_breakpoints() -> None:
    model = chat_model(Tier.LARGE, settings=_settings())
    prompt = [SystemMessage("You classify messages."), HumanMessage("hello")]
    payload = model._get_request_payload(prompt, **cache_tail_kwargs(model))  # type: ignore[attr-defined]
    assert payload["system"][0]["cache_control"] == EPHEMERAL
    assert payload["messages"][-1]["content"][-1]["cache_control"] == EPHEMERAL
    assert "cache_tail" not in payload


def test_prompt_cache_off_and_other_providers_send_no_markers() -> None:
    off = chat_model(Tier.LARGE, settings=_settings(prompt_cache=False))
    payload = off._get_request_payload([SystemMessage("s"), HumanMessage("h")])  # type: ignore[attr-defined]
    assert "cache_control" not in str(payload)
    openai = chat_model(
        Tier.LARGE, settings=_settings(model_profile=ModelProfile.VOCAREUM, vocareum_api_key="k")
    )
    assert cache_tail_kwargs(openai) == {}


# ------------------------------------------------------------------------------ answer cache


def test_answer_cache_hits_only_similar_questions_in_the_same_scope() -> None:
    cache = AnswerCache(min_similarity=0.97)
    cache.store("pulsefit", 3, "en", [1.0, 0.0], "Hi {first_name}! Up to 60 days.", {"n": 1})
    hit = cache.lookup("pulsefit", 3, "en", [0.99, 0.05])
    assert hit is not None
    assert hit.text_for("Ben") == "Hi Ben! Up to 60 days."
    assert hit.text_for(None) == "Hi! Up to 60 days."
    assert cache.lookup("pulsefit", 3, "en", [0.8, 0.6]) is None  # similarity 0.8
    assert cache.lookup("pulsefit", 4, "en", [1.0, 0.0]) is None  # KB changed
    assert cache.lookup("pulsefit", 3, "de", [1.0, 0.0]) is None  # other reply language
    assert cache.lookup("othergym", 3, "en", [1.0, 0.0]) is None  # other tenant
    assert (cache.hits, cache.misses) == (1, 4)


def test_answer_cache_expires_and_evicts() -> None:
    cache = AnswerCache(ttl_s=0.0, size=1)
    cache.store("t", 1, "en", [1.0], "a", {})
    time.sleep(0.01)
    assert cache.lookup("t", 1, "en", [1.0]) is None
    big = AnswerCache(size=1)
    big.store("t", 1, "en", [1.0, 0.0], "old", {})
    big.store("t", 1, "en", [0.0, 1.0], "new", {})
    assert big.lookup("t", 1, "en", [1.0, 0.0]) is None
    hit = big.lookup("t", 1, "en", [0.0, 1.0])
    assert hit is not None
    assert hit.template == "new"


def test_only_shareable_answers_are_cached() -> None:
    assert cacheable_text("Hi Anna! Annabelle classes run daily.", "Anna") == (
        f"Hi {NAME}! Annabelle classes run daily."
    )
    assert cacheable_text("We mailed [EMAIL] the receipt.", None) is None


# ------------------------------------------------------------------------------ single flight


async def test_identical_searches_run_once_and_join_the_prefetch() -> None:
    import asyncio
    from typing import Any

    from support_agent.rag.embeddings import HashingEmbeddings
    from support_agent.rag.rerank import LexicalReranker
    from support_agent.rag.retrieval import RetrievalResult, Retriever

    ret = Retriever(None, HashingEmbeddings(8), LexicalReranker(), "t", "fake")  # type: ignore[arg-type]
    calls = 0

    async def version(max_age_s: float = 30.0) -> int:
        return 1

    async def search(*args: Any) -> RetrievalResult:
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.05)
        return RetrievalResult(
            query="q", method="m", kb_version=1, chunks=[], context=[], timings_ms={}
        )

    ret.kb_version = version  # type: ignore[method-assign]
    ret._search = search  # type: ignore[method-assign]
    ret.prefetch("How do I freeze?")
    await asyncio.sleep(0)  # the prefetch starts
    _first, _second = await asyncio.gather(
        ret.retrieve("How do I freeze?"), ret.retrieve("how do i freeze?")
    )
    assert calls == 1
    assert ret.prefetch_joins == 2
    assert (await ret.retrieve("How do I freeze?")).cache_hit
