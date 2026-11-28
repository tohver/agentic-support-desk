"""The model factory builds clients for each profile with the right endpoint and key."""

from __future__ import annotations

import pytest
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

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
        "vocareum_api_key": None,
        "openai_api_key": None,
        "anthropic_api_key": None,
        "model_small": None,
        "model_large": None,
        "embedding_profile": EmbeddingProfile.AUTO,
    }
    base.update(kw)
    return Settings(_env_file=None, **base)  # type: ignore[call-arg]


def test_vocareum_profile_uses_proxy_url_and_vocareum_key() -> None:
    s = make(model_profile=ModelProfile.VOCAREUM, vocareum_api_key="voc-key")
    model = chat_model(Tier.LARGE, settings=s)
    assert isinstance(model, ChatOpenAI)
    assert model.openai_api_base == "https://openai.vocareum.com/v1"
    assert model.openai_api_key is not None
    assert model.openai_api_key.get_secret_value() == "voc-key"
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
    s = make(model_profile=ModelProfile.VOCAREUM)
    with pytest.raises(ModelConfigError, match="VOCAREUM_API_KEY"):
        chat_model(Tier.SMALL, settings=s)


def test_qualified_model_name_switches_provider_per_tier() -> None:
    s = make(
        model_profile=ModelProfile.VOCAREUM,
        vocareum_api_key="voc-key",
        anthropic_api_key="ant-key",
        model_large="anthropic:claude-sonnet-5-5",
    )
    assert resolve_model(Tier.LARGE, s).provider == "anthropic"
    assert resolve_model(Tier.SMALL, s).provider == "vocareum"
    assert isinstance(chat_model(Tier.LARGE, settings=s), ChatAnthropic)


def test_reasoning_model_gets_temperature_only_without_reasoning() -> None:
    s = make(vocareum_api_key="k", reasoning_effort_small="none", reasoning_effort_large="low")
    small = chat_model(Tier.SMALL, settings=s, temperature=0.0)
    large = chat_model(Tier.LARGE, settings=s, temperature=0.0)
    assert isinstance(small, ChatOpenAI)
    assert isinstance(large, ChatOpenAI)
    assert small.temperature == 0.0
    assert large.temperature is None
    assert large.reasoning_effort == "low"


def test_responses_api_is_switchable() -> None:
    # tool calling + reasoning on gpt-5.x needs the Responses API (rejected on chat completions)
    on = chat_model(Tier.LARGE, settings=make(vocareum_api_key="k"))
    off = chat_model(
        Tier.LARGE, settings=make(vocareum_api_key="k", openai_use_responses_api=False)
    )
    assert isinstance(on, ChatOpenAI)
    assert isinstance(off, ChatOpenAI)
    assert on.use_responses_api is True
    assert not off.use_responses_api


def test_tracing_metadata_records_profile_and_model() -> None:
    s = make(vocareum_api_key="k")
    model = chat_model(Tier.SMALL, settings=s)
    assert model.metadata is not None
    assert model.metadata["model_profile"] == "vocareum"
    assert model.metadata["model"] == "vocareum:gpt-5.4-mini"


@pytest.mark.parametrize(
    ("profile", "key_field", "url"),
    [
        (ModelProfile.VOCAREUM, "vocareum_api_key", "https://openai.vocareum.com/v1"),
        (ModelProfile.OPENAI, "openai_api_key", None),
    ],
)
def test_embeddings_follow_profile(profile: ModelProfile, key_field: str, url: str | None) -> None:
    s = make(model_profile=profile, **{key_field: "k"})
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
    s = make(vocareum_api_key="super-secret-key")
    assert "super-secret-key" not in repr(describe(s))
