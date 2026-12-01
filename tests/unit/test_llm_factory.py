"""The model factory builds clients for each profile with the right endpoint and key."""

from __future__ import annotations

import pytest
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pydantic import BaseModel

from support_agent.config import EmbeddingProfile, ModelProfile, Settings, Tier
from support_agent.llm import (
    ModelConfigError,
    chat_model,
    describe,
    embedding_identity,
    embeddings,
    resolve_model,
)
from support_agent.rag.embeddings import HashingEmbeddings


def make(**kw: object) -> Settings:
    base: dict[str, object] = {
        "openai_api_key": None,
        "openai_base_url": None,
        "anthropic_base_url": None,
        "anthropic_api_key": None,
        "model_small": None,
        "model_large": None,
        "embedding_profile": EmbeddingProfile.AUTO,
    }
    base.update(kw)
    return Settings(_env_file=None, **base)  # type: ignore[call-arg]


def test_openai_profile_accepts_a_compatible_endpoint() -> None:
    s = make(
        model_profile=ModelProfile.OPENAI,
        openai_api_key="gw-key",
        openai_base_url="https://gateway.example/v1",
    )
    model = chat_model(Tier.LARGE, settings=s)
    assert isinstance(model, ChatOpenAI)
    assert model.openai_api_base == "https://gateway.example/v1"
    assert model.openai_api_key is not None
    assert model.openai_api_key.get_secret_value() == "gw-key"
    assert model.model_name == "gpt-5.5"


def test_openai_profile_uses_default_url_and_openai_key() -> None:
    s = make(model_profile=ModelProfile.OPENAI, openai_api_key="oa-key")
    model = chat_model(Tier.SMALL, settings=s)
    assert isinstance(model, ChatOpenAI)
    assert model.openai_api_base in (None, "https://api.openai.com/v1")
    assert model.openai_api_key is not None
    assert model.openai_api_key.get_secret_value() == "oa-key"
    assert model.model_name == "gpt-5.4-mini"


def test_missing_key_raises_clear_error() -> None:
    s = make(model_profile=ModelProfile.OPENAI)
    with pytest.raises(ModelConfigError, match="OPENAI_API_KEY"):
        chat_model(Tier.SMALL, settings=s)


def test_qualified_model_name_switches_provider_per_tier() -> None:
    s = make(
        model_profile=ModelProfile.OPENAI,
        openai_api_key="oa-key",
        anthropic_api_key="ant-key",
        model_large="anthropic:claude-sonnet-5-5",
    )
    assert resolve_model(Tier.LARGE, s).provider == "anthropic"
    assert resolve_model(Tier.SMALL, s).provider == "openai"
    assert isinstance(chat_model(Tier.LARGE, settings=s), ChatAnthropic)


def test_anthropic_profile_uses_base_url_effort_and_no_sampling_params() -> None:
    s = make(
        model_profile=ModelProfile.ANTHROPIC,
        anthropic_api_key="ant-key",
        anthropic_base_url="https://proxy.example",
        reasoning_effort_small="none",
        reasoning_effort_large="low",
    )
    small = chat_model(Tier.SMALL, settings=s, temperature=0.0)
    large = chat_model(Tier.LARGE, settings=s, temperature=0.0)
    assert isinstance(small, ChatAnthropic)
    assert isinstance(large, ChatAnthropic)
    assert small.model == "claude-haiku-5-5"
    assert large.model == "claude-sonnet-5-5"
    assert small.anthropic_api_url == "https://proxy.example"
    assert small.reasoning_effort == "low"  # "none" is not a Claude level
    assert large.reasoning_effort == "low"
    assert small.temperature is None  # Claude 5.x rejects non-default sampling parameters
    assert describe(s, urls=True)["base_url_small"] == "https://proxy.example"
    assert describe(s)["base_url_small"] == "(custom endpoint)"  # reports do not store URLs


def test_older_claude_keeps_temperature() -> None:
    s = make(
        model_profile=ModelProfile.ANTHROPIC,
        anthropic_api_key="ant-key",
        model_small="claude-haiku-4-5",
    )
    model = chat_model(Tier.SMALL, settings=s, temperature=0.0)
    assert isinstance(model, ChatAnthropic)
    assert model.temperature == 0.0


def test_claude_structured_output_uses_json_schema() -> None:
    class Verdict(BaseModel):
        ok: bool

    s = make(model_profile=ModelProfile.ANTHROPIC, anthropic_api_key="ant-key")
    bound = chat_model(Tier.LARGE, settings=s).with_structured_output(Verdict)
    first = bound.first  # type: ignore[attr-defined]
    assert "format" in first.kwargs["output_config"]
    assert "tool_choice" not in first.kwargs


def test_claude_forced_tool_choice_becomes_auto() -> None:
    class Ping(BaseModel):
        ok: bool

    s = make(model_profile=ModelProfile.ANTHROPIC, anthropic_api_key="ant-key")
    bound = chat_model(Tier.LARGE, settings=s).bind_tools([Ping], tool_choice="any")
    assert bound.kwargs["tool_choice"] == {"type": "auto"}  # type: ignore[attr-defined]


def test_reasoning_model_gets_temperature_only_without_reasoning() -> None:
    s = make(
        model_profile=ModelProfile.OPENAI,
        openai_api_key="k",
        reasoning_effort_small="none",
        reasoning_effort_large="low",
    )
    small = chat_model(Tier.SMALL, settings=s, temperature=0.0)
    large = chat_model(Tier.LARGE, settings=s, temperature=0.0)
    assert isinstance(small, ChatOpenAI)
    assert isinstance(large, ChatOpenAI)
    assert small.temperature == 0.0
    assert large.temperature is None
    assert large.reasoning_effort == "low"


def test_responses_api_is_switchable() -> None:
    # tool calling + reasoning on gpt-5.x needs the Responses API (rejected on chat completions)
    openai = {"model_profile": ModelProfile.OPENAI, "openai_api_key": "k"}
    on = chat_model(Tier.LARGE, settings=make(**openai))
    off = chat_model(Tier.LARGE, settings=make(**openai, openai_use_responses_api=False))
    assert isinstance(on, ChatOpenAI)
    assert isinstance(off, ChatOpenAI)
    assert on.use_responses_api is True
    assert not off.use_responses_api


def test_tracing_metadata_records_profile_and_model() -> None:
    s = make(model_profile=ModelProfile.OPENAI, openai_api_key="k")
    model = chat_model(Tier.SMALL, settings=s)
    assert model.metadata is not None
    assert model.metadata["model_profile"] == "openai"
    assert model.metadata["model"] == "openai:gpt-5.4-mini"


@pytest.mark.parametrize("url", ["https://gateway.example/v1", None])
def test_embeddings_follow_profile(url: str | None) -> None:
    s = make(model_profile=ModelProfile.OPENAI, openai_api_key="k", openai_base_url=url)
    emb = embeddings(s)
    assert isinstance(emb, OpenAIEmbeddings)
    assert emb.dimensions == 512
    assert emb.openai_api_base == url
    assert embedding_identity(s) == "openai:text-embedding-3-small:512"


def test_anthropic_profile_embeddings_fall_back_to_local_without_openai_key() -> None:
    s = make(model_profile=ModelProfile.ANTHROPIC, anthropic_api_key="a")
    assert embedding_identity(s).startswith("local:")


def test_fake_embeddings_are_deterministic_and_normalised() -> None:
    s = make(embedding_profile=EmbeddingProfile.FAKE)
    emb = embeddings(s)
    assert isinstance(emb, HashingEmbeddings)
    a, b = emb.embed_query("reset password"), emb.embed_query("reset password")
    assert a == b
    assert abs(sum(x * x for x in a) - 1.0) < 1e-9


def test_describe_never_contains_keys() -> None:
    s = make(model_profile=ModelProfile.OPENAI, openai_api_key="super-secret-key")
    assert "super-secret-key" not in repr(describe(s))
