"""Single factory for chat models and embeddings.

This is the only module that reads API keys and base URLs. Every other module asks for a model by
*tier* (`Tier.SMALL` / `Tier.LARGE`) and never knows which provider is behind it.

Model names can be plain (`gpt-5.5`, resolved through the active `MODEL_PROFILE`) or qualified as
`provider:model` (e.g. `anthropic:claude-sonnet-5-5`, `openai:gpt-5.5`), which switches the provider
for that tier only. Unknown providers are delegated to LangChain's `init_chat_model`, so any
LangChain-supported provider works if its integration package and key are installed.
"""

from __future__ import annotations

import functools
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import httpx
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable

from support_agent.config import (
    PROFILE_DEFAULT_MODELS,
    EmbeddingProfile,
    ModelProfile,
    Settings,
    Tier,
    get_settings,
)
from support_agent.rag.embeddings import HashingEmbeddings, LocalEmbeddings

OPENAI_COMPATIBLE = {ModelProfile.VOCAREUM.value, ModelProfile.OPENAI.value}


# Errors worth retrying that the provider SDKs do not retry themselves. Seen on the Vocareum
# proxy: an occasional response body with trailing data ("JSONDecodeError: Extra data").
TRANSIENT_ERRORS: tuple[type[BaseException], ...] = (
    json.JSONDecodeError,
    httpx.TransportError,
    TimeoutError,
)


def resilient[I, O](runnable: Runnable[I, O], attempts: int = 3) -> Runnable[I, O]:
    """Wrap a model/chain with retries (exponential backoff with jitter) on transient errors."""
    return runnable.with_retry(
        retry_if_exception_type=TRANSIENT_ERRORS,
        wait_exponential_jitter=True,
        stop_after_attempt=attempts,
    )


class ModelConfigError(RuntimeError):
    """Raised when the active profile lacks a key or names an unusable model."""


@dataclass(frozen=True)
class ModelSpec:
    """Resolved model: provider, model name and endpoint (never the key)."""

    tier: str
    provider: str
    model: str
    base_url: str | None

    @property
    def label(self) -> str:
        return f"{self.provider}:{self.model}"


def _endpoint(provider: str, settings: Settings) -> tuple[str | None, str | None]:
    """Return (api_key, base_url) for an OpenAI-compatible or Anthropic provider."""
    if provider == ModelProfile.VOCAREUM:
        key = settings.vocareum_api_key
        return (key.get_secret_value() if key else None, settings.vocareum_base_url)
    if provider == ModelProfile.OPENAI:
        key = settings.openai_api_key
        return (key.get_secret_value() if key else None, settings.openai_base_url)
    if provider == ModelProfile.ANTHROPIC:
        key = settings.anthropic_api_key
        return (key.get_secret_value() if key else None, settings.anthropic_base_url)
    return (None, None)


def _key_var(provider: str) -> str:
    return f"{provider.upper()}_API_KEY"


def resolve_model(tier: Tier, settings: Settings | None = None) -> ModelSpec:
    settings = settings or get_settings()
    configured = settings.model_small if tier is Tier.SMALL else settings.model_large
    name = configured or PROFILE_DEFAULT_MODELS[settings.model_profile][tier]
    provider = settings.model_profile.value
    if ":" in name:
        provider, name = name.split(":", 1)
    _, base_url = _endpoint(provider, settings)
    return ModelSpec(tier=tier.value, provider=provider, model=name, base_url=base_url)


def _is_openai_reasoning_model(model: str) -> bool:
    return model.startswith(("gpt-5", "o1", "o3", "o4"))


# Claude 5.x models reject non-default sampling parameters (temperature etc.) with a 400.
_CLAUDE_5 = re.compile(r"^claude-[a-z]+-5(?:-|$)")

ClaudeEffort = Literal["low", "medium", "high", "xhigh", "max"]


def _claude_effort(effort: str | None) -> ClaudeEffort | None:
    """Map the shared effort setting to Claude's levels ("none"/"minimal" -> "low")."""
    if not effort:
        return None
    if effort in ("none", "minimal"):
        return "low"
    if effort in ("low", "medium", "high", "xhigh", "max"):
        return effort  # type: ignore[return-value]
    raise ModelConfigError(f"unknown reasoning effort {effort!r}")


@functools.cache
def _chat_anthropic_class() -> type[BaseChatModel]:
    from langchain_anthropic import ChatAnthropic

    class StructuredChatAnthropic(ChatAnthropic):
        """ChatAnthropic adapted to Claude 5.x: no forced tool calls; prompt caching.

        LangChain's structured output forces a tool call, which Claude 5.5 models reject (forced
        `tool_choice` returns a 400) and which conflicts with adaptive thinking. The JSON-schema
        method uses constrained decoding instead, so the output always matches the schema.
        `bind_tools` downgrades a forced choice to "auto" for the same reason.

        With `prompt_cache`, the first system block (the static instructions; nodes put
        per-request context in a later block) gets a cache breakpoint, so tools + instructions
        are read from the cache by every later request. `cache_tail=True` (bound per call by the
        tool-loop agent) adds a breakpoint on the last message: each tool round then reads the
        previous round's prompt. Prefixes below the model's minimum are simply not cached.
        """

        prompt_cache: bool = False

        def _get_request_payload(
            self, input_: Any, *, stop: list[str] | None = None, **kwargs: Any
        ) -> dict[str, Any]:
            tail = bool(kwargs.pop("cache_tail", False))
            payload: dict[str, Any] = super()._get_request_payload(input_, stop=stop, **kwargs)
            if self.prompt_cache:
                mark_prompt_cache(payload, tail=tail)
            return payload

        def with_structured_output(
            self,
            schema: dict[str, Any] | type,
            *,
            include_raw: bool = False,
            method: Literal["function_calling", "json_schema"] = "json_schema",
            **kwargs: Any,
        ) -> Runnable[Any, Any]:
            return super().with_structured_output(
                schema, include_raw=include_raw, method=method, **kwargs
            )

        def bind_tools(
            self,
            tools: Sequence[Any],
            *,
            tool_choice: dict[str, str] | str | None = None,
            **kwargs: Any,
        ) -> Runnable[Any, Any]:
            # Claude 5.x rejects a forced tool choice ("any" or a named tool) with a 400, and it
            # conflicts with thinking: fall back to "auto"; callers must handle a text reply.
            if _CLAUDE_5.match(self.model) and tool_choice not in (None, "auto", "none"):
                tool_choice = "auto"
            return super().bind_tools(tools, tool_choice=tool_choice, **kwargs)

    return StructuredChatAnthropic


EPHEMERAL = {"type": "ephemeral"}


def mark_prompt_cache(payload: dict[str, Any], *, tail: bool) -> None:
    """Add Anthropic cache breakpoints to a request payload (in place; at most two)."""
    system = payload.get("system")
    if isinstance(system, str) and system:
        payload["system"] = [{"type": "text", "text": system, "cache_control": EPHEMERAL}]
    elif isinstance(system, list) and system and isinstance(system[0], dict):
        system[0] = {**system[0], "cache_control": EPHEMERAL}
    if not tail or not payload.get("messages"):
        return
    last = payload["messages"][-1]
    content = last.get("content")
    if isinstance(content, str) and content:
        last["content"] = [{"type": "text", "text": content, "cache_control": EPHEMERAL}]
    elif isinstance(content, list) and content and isinstance(content[-1], dict):
        content[-1] = {**content[-1], "cache_control": EPHEMERAL}


def cache_tail_kwargs(model: BaseChatModel) -> dict[str, Any]:
    """Bind kwargs that cache a growing tool-loop conversation (empty for other providers)."""
    return {"cache_tail": True} if getattr(model, "prompt_cache", False) else {}


def chat_model(
    tier: Tier,
    *,
    temperature: float | None = 0.0,
    settings: Settings | None = None,
    **kwargs: Any,
) -> BaseChatModel:
    """Build a chat model for a tier. `temperature=None` keeps the provider default."""
    settings = settings or get_settings()
    spec = resolve_model(tier, settings)
    metadata = {"model_profile": settings.model_profile.value, "model": spec.label, "tier": tier}
    tags = [f"tier:{tier.value}", f"model:{spec.label}"]
    common: dict[str, Any] = {
        "timeout": settings.llm_timeout_s,
        "max_retries": settings.llm_max_retries,
        "metadata": metadata,
        "tags": tags,
    }

    if spec.provider in OPENAI_COMPATIBLE:
        from langchain_openai import ChatOpenAI

        api_key, base_url = _endpoint(spec.provider, settings)
        if not api_key:
            raise ModelConfigError(f"{_key_var(spec.provider)} is not set")
        params: dict[str, Any] = {"model": spec.model, "api_key": api_key, **common}
        if base_url:
            params["base_url"] = base_url
        if settings.openai_use_responses_api:
            params["use_responses_api"] = True
        effort = settings.reasoning_effort_small
        if tier is Tier.LARGE:
            effort = settings.reasoning_effort_large
        if _is_openai_reasoning_model(spec.model):
            if effort:
                params["reasoning_effort"] = effort
            # Reasoning models accept a temperature only with reasoning disabled.
            if temperature is not None and effort == "none":
                params["temperature"] = temperature
        elif temperature is not None:
            params["temperature"] = temperature
        return ChatOpenAI(**params, **kwargs)

    if spec.provider == ModelProfile.ANTHROPIC:
        api_key, base_url = _endpoint(spec.provider, settings)
        if not api_key:
            raise ModelConfigError("ANTHROPIC_API_KEY is not set")
        anthropic_params: dict[str, Any] = {
            "model": spec.model,
            "api_key": api_key,
            "max_tokens": 4096,
            **common,
        }
        if base_url:
            anthropic_params["base_url"] = base_url
        large = tier is Tier.LARGE
        claude_effort = _claude_effort(
            settings.reasoning_effort_large if large else settings.reasoning_effort_small
        )
        if claude_effort:
            anthropic_params["reasoning_effort"] = claude_effort
        if temperature is not None and not _CLAUDE_5.match(spec.model):
            anthropic_params["temperature"] = temperature
        anthropic_params["prompt_cache"] = settings.prompt_cache
        return _chat_anthropic_class()(**anthropic_params, **kwargs)

    # Any other LangChain provider ("google_genai:...", "mistralai:...", ...): its integration
    # package reads its own key variable.
    from langchain.chat_models import init_chat_model

    try:
        model = init_chat_model(
            spec.model, model_provider=spec.provider, temperature=temperature, **common, **kwargs
        )
    except Exception as exc:  # provider package missing or key not set
        raise ModelConfigError(f"cannot build {spec.label}: {exc}") from exc
    if not isinstance(model, BaseChatModel):
        raise ModelConfigError(f"{spec.label} is not a chat model")
    return model


def embedding_profile(settings: Settings | None = None) -> EmbeddingProfile:
    settings = settings or get_settings()
    if settings.embedding_profile is not EmbeddingProfile.AUTO:
        return settings.embedding_profile
    if settings.model_profile.value in OPENAI_COMPATIBLE:
        return EmbeddingProfile(settings.model_profile.value)
    # Non-OpenAI chat profile: use OpenAI embeddings if a key exists, otherwise a local model.
    if settings.openai_api_key:
        return EmbeddingProfile.OPENAI
    if settings.vocareum_api_key:
        return EmbeddingProfile.VOCAREUM
    return EmbeddingProfile.LOCAL


def embedding_identity(settings: Settings | None = None) -> str:
    """Identifier stored with the vector index; a mismatch means the index must be rebuilt."""
    settings = settings or get_settings()
    profile = embedding_profile(settings)
    if profile is EmbeddingProfile.LOCAL:
        return f"local:{settings.local_embedding_model}:{settings.embedding_dimensions}"
    if profile is EmbeddingProfile.FAKE:
        return f"fake:hashing:{settings.embedding_dimensions}"
    # Vocareum proxies OpenAI, so both produce identical vectors for the same model.
    return f"openai:{settings.embedding_model}:{settings.embedding_dimensions}"


def embeddings(settings: Settings | None = None) -> Embeddings:
    settings = settings or get_settings()
    profile = embedding_profile(settings)
    if profile is EmbeddingProfile.FAKE:
        return HashingEmbeddings(settings.embedding_dimensions)
    if profile is EmbeddingProfile.LOCAL:
        return LocalEmbeddings(settings.local_embedding_model, settings.embedding_dimensions)

    from langchain_openai import OpenAIEmbeddings

    api_key, base_url = _endpoint(profile.value, settings)
    if not api_key:
        raise ModelConfigError(f"{_key_var(profile.value)} is not set (needed for embeddings)")
    params: dict[str, Any] = {
        "model": settings.embedding_model,
        "dimensions": settings.embedding_dimensions,
        "api_key": api_key,
        "chunk_size": 100,  # batch size per request
        "max_retries": settings.llm_max_retries,
        # Send raw strings: proxies do not always accept pre-tokenised input.
        "check_embedding_ctx_length": False,
    }
    if base_url:
        params["base_url"] = base_url
    return OpenAIEmbeddings(**params)


def describe(settings: Settings | None = None) -> dict[str, Any]:
    """Human-readable summary of the active configuration (no secrets)."""
    settings = settings or get_settings()
    out: dict[str, Any] = {"model_profile": settings.model_profile.value}
    for tier in Tier:
        spec = resolve_model(tier, settings)
        out[f"model_{tier.value}"] = spec.label
        out[f"base_url_{tier.value}"] = spec.base_url or "(provider default)"
    eprofile = embedding_profile(settings)
    out["embedding_profile"] = eprofile.value
    out["embedding"] = embedding_identity(settings)
    if eprofile.value in OPENAI_COMPATIBLE:
        out["embedding_base_url"] = _endpoint(eprofile.value, settings)[1] or "(provider default)"
    out["reranker"] = f"{settings.reranker.value}:{settings.reranker_model}"
    return out
