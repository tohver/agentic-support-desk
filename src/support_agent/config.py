"""Application settings loaded from environment variables (and `.env`).

Only `support_agent.llm` may read model API keys and base URLs from these settings (the optional
Langfuse keys are read by `support_agent.observability.tracing`).
"""

from __future__ import annotations

from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Signing secrets that are published in this repository; tokens signed with them can be forged.
DEV_JWT_SECRET = "dev-only-secret-change-me-in-production-0123456789"
EXAMPLE_JWT_SECRET = "change-me-to-a-random-string-of-at-least-32-bytes"
PUBLIC_JWT_SECRETS = frozenset({DEV_JWT_SECRET, EXAMPLE_JWT_SECRET})


class ModelProfile(StrEnum):
    """How chat models (and by default embeddings) are reached."""

    OPENAI = "openai"  # OpenAI API, or any OpenAI-compatible endpoint via OPENAI_BASE_URL
    ANTHROPIC = "anthropic"  # Anthropic API for chat (ANTHROPIC_BASE_URL optional)


class EmbeddingProfile(StrEnum):
    """Where embeddings come from. `auto` = the chat profile if it is OpenAI-compatible."""

    AUTO = "auto"
    OPENAI = "openai"
    LOCAL = "local"  # sentence-transformers model, zero API cost
    FAKE = "fake"  # deterministic hashing embeddings (tests, offline demos)


class RerankerKind(StrEnum):
    LOCAL = "local"  # cross-encoder via sentence-transformers
    LLM = "llm"  # small chat model scores the candidates
    NONE = "none"  # keep the fused order
    FAKE = "fake"  # lexical overlap (tests)


class Tier(StrEnum):
    SMALL = "small"
    LARGE = "large"


# Default model names per profile; each can be overridden with MODEL_SMALL / MODEL_LARGE.
PROFILE_DEFAULT_MODELS: dict[ModelProfile, dict[Tier, str]] = {
    ModelProfile.OPENAI: {Tier.SMALL: "gpt-5.4-mini", Tier.LARGE: "gpt-5.5"},
    ModelProfile.ANTHROPIC: {Tier.SMALL: "claude-haiku-5-5", Tier.LARGE: "claude-sonnet-5-5"},
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- model connection profile -------------------------------------------------------
    # The committed calibration was fitted on the Anthropic profile (see config/calibration.json).
    model_profile: ModelProfile = ModelProfile.ANTHROPIC
    openai_api_key: SecretStr | None = None
    openai_base_url: str | None = None  # None = api.openai.com
    anthropic_api_key: SecretStr | None = None
    anthropic_base_url: str | None = None  # None = api.anthropic.com

    # A model name may be plain ("gpt-5.5", uses the active profile) or "provider:model"
    # (e.g. "anthropic:claude-sonnet-5-5"), which selects that provider for this tier only.
    model_small: str | None = None
    model_large: str | None = None
    # Reasoning effort. OpenAI reasoning models: "none" allows temperature control. Claude:
    # mapped to `output_config.effort` ("none" -> "low", the lowest level Claude 5.x accepts).
    reasoning_effort_small: str | None = "none"
    reasoning_effort_large: str | None = "low"
    # OpenAI Responses API instead of Chat Completions. Needed for tool calling with reasoning
    # models (gpt-5.x rejects function tools + reasoning_effort on /v1/chat/completions).
    openai_use_responses_api: bool = True
    llm_timeout_s: float = 60.0
    llm_max_retries: int = 2

    embedding_profile: EmbeddingProfile = EmbeddingProfile.AUTO
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = 512
    # Matryoshka-trained (768 -> 512 without retraining), so it fits the 512-dim index column.
    local_embedding_model: str = "Snowflake/snowflake-arctic-embed-m-v1.5"

    reranker: RerankerKind = RerankerKind.LOCAL
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L6-v2"

    # --- storage --------------------------------------------------------------------------
    database_url: str = "postgresql+psycopg://support:support@localhost:5432/support"

    # --- graph limits and decision thresholds ---------------------------------------------
    max_turns_per_ticket: int = 8
    max_tool_rounds: int = 6
    history_max_turns: int = 6  # turns sent verbatim to the LLM; older ones are digested
    # Thresholds come from the calibration file written by scripts/calibrate.py. Setting one of
    # the variables below overrides the file (experiments only; the eval report states it).
    calibration_file: Path | None = PROJECT_ROOT / "config" / "calibration.json"
    classifier_min_confidence: float | None = None
    evidence_min_score: float | None = None  # top re-rank score below this: no LLM call
    answer_min_confidence: float | None = None  # calibrated probability of a correct answer
    # Retrieval runs in the knowledge base's language; other languages are translated first.
    kb_language: str = "en"

    # --- long-term memory ---------------------------------------------------------------------
    memory_enabled: bool = True
    memory_recall_limit: int = 3  # ticket summaries per turn (all preferences are recalled)
    memory_summary_ttl_days: int = 365  # retention, counted from the last write
    memory_preference_ttl_days: int = 730
    # Pre-filter for merging repeated ticket summaries: stored summaries at least this similar
    # are shown to the small model, which confirms true repeats. Chosen on
    # data/eval/memory_pairs.jsonl to keep >= 95 % of the duplicates (scripts/eval.py --suite
    # memory); depends on the embedding model, re-check after a change.
    memory_dedup_min_similarity: float = 0.50
    memory_idle_hours: int = 24  # open tickets without activity this long are consolidated

    # --- service --------------------------------------------------------------------------
    default_tenant: str = "pulsefit"
    # The default (and the .env.example value) are public: fine for tests, refused by the API and
    # the MCP server at start-up (`auth.require_private_jwt_secret`).
    jwt_secret: SecretStr = SecretStr(DEV_JWT_SECRET)
    jwt_algorithm: str = "HS256"
    rate_limit_per_minute: int = 30  # API requests per customer (messages, confirmations)
    max_message_chars: int = 4000
    confirmation_ttl_minutes: int = 15  # a pending yes/no older than this is declined
    log_level: str = "INFO"
    log_format: Literal["json", "text"] = "json"

    # --- performance ----------------------------------------------------------------------
    # Provider prompt caching (Claude: a cache breakpoint after the static system prompt, and a
    # moving one in the account agent's tool loop). OpenAI caches long prefixes automatically.
    prompt_cache: bool = True
    # Start the knowledge search in the query builder, in parallel with the classifier.
    retrieval_prefetch: bool = True
    # Semantic answer cache for generic knowledge answers (first message of a ticket only, never
    # personalised or account answers). 0.97 = near-identical questions; see design/PERFORMANCE.md.
    answer_cache_enabled: bool = True
    answer_cache_min_similarity: float = 0.97
    answer_cache_ttl_s: float = 3600.0
    answer_cache_size: int = 1000

    # --- tracing (Langfuse keys are read only by support_agent.observability.tracing) ------
    langfuse_public_key: SecretStr | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_host: str | None = Field(default=None, alias="LANGFUSE_HOST")

    environment: Literal["dev", "test", "prod"] = "dev"

    @field_validator("calibration_file")
    @classmethod
    def _relative_to_project(cls, v: Path | None) -> Path | None:
        return v if v is None or v.is_absolute() else PROJECT_ROOT / v

    @field_validator("jwt_secret")
    @classmethod
    def _secret_long_enough(cls, v: SecretStr) -> SecretStr:
        if len(v.get_secret_value().encode()) < 32:
            raise ValueError("JWT_SECRET must be at least 32 bytes for HS256")
        return v

    @property
    def psycopg_dsn(self) -> str:
        """Plain libpq DSN (used by LangGraph's PostgresSaver/PostgresStore)."""
        return self.database_url.replace("postgresql+psycopg://", "postgresql://", 1)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
