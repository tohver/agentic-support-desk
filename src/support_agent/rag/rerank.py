"""Re-ranking behind one interface: local cross-encoder, LLM scorer, lexical fake, or none."""

from __future__ import annotations

import logging
import re
from typing import Any, Protocol

from pydantic import BaseModel, Field

from support_agent.config import RerankerKind, Settings, Tier, get_settings

log = logging.getLogger(__name__)
_WORD = re.compile(r"[a-z0-9]+")


class Reranker(Protocol):
    name: str

    def score(self, query: str, passages: list[str]) -> list[float]:
        """Relevance scores in [0, 1], one per passage, higher is better."""
        ...


class NoopReranker:
    """Keeps the incoming order (scores decrease with position)."""

    name = "none"

    def score(self, query: str, passages: list[str]) -> list[float]:
        return [1.0 / (1 + i) for i in range(len(passages))]


class LexicalReranker:
    """Deterministic word-overlap scorer used in tests (no model download)."""

    name = "fake-lexical"

    def score(self, query: str, passages: list[str]) -> list[float]:
        q = set(_WORD.findall(query.lower()))
        out = []
        for p in passages:
            words = set(_WORD.findall(p.lower()))
            out.append(len(q & words) / (len(q) or 1))
        return out


class CrossEncoderReranker:
    """sentence-transformers CrossEncoder (e.g. BAAI/bge-reranker-base), lazily loaded."""

    def __init__(self, model_name: str) -> None:
        self.name = f"cross-encoder:{model_name}"
        self.model_name = model_name
        self._model: Any = None

    def _get(self) -> Any:
        if self._model is None:
            import torch
            from sentence_transformers import CrossEncoder

            kwargs: dict[str, Any] = {"max_length": 384, "activation_fn": torch.nn.Sigmoid()}
            try:
                self._model = CrossEncoder(self.model_name, **kwargs)
            except OSError as exc:
                # A stale cached Hugging Face token yields 401 even for public models:
                # retry anonymously before giving up.
                if "401" not in str(exc):
                    raise
                log.warning("HF auth failed (%s); retrying anonymously", type(exc).__name__)
                self._model = CrossEncoder(self.model_name, token=False, **kwargs)
        return self._model

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        # The sigmoid activation is set explicitly, so scores are in (0, 1) for every model.
        raw = self._get().predict([(query, p) for p in passages], batch_size=32)
        return [float(s) for s in raw]


class _Scores(BaseModel):
    scores: list[float] = Field(description="relevance 0..1 for each passage, in input order")


class LLMReranker:
    """Small chat model rates all candidates in one structured call."""

    def __init__(self, settings: Settings) -> None:
        from support_agent.llm import chat_model

        self.name = "llm"
        self._model = chat_model(Tier.SMALL, settings=settings).with_structured_output(_Scores)

    def score(self, query: str, passages: list[str]) -> list[float]:
        listing = "\n".join(f"[{i}] {p[:800]}" for i, p in enumerate(passages))
        result = self._model.invoke(
            "Rate how well each passage answers the question (0 = irrelevant, 1 = fully).\n"
            f"Question: {query}\nPassages:\n{listing}"
        )
        assert isinstance(result, _Scores)
        scores = (result.scores + [0.0] * len(passages))[: len(passages)]
        return [min(1.0, max(0.0, s)) for s in scores]


def build_reranker(settings: Settings | None = None) -> Reranker:
    settings = settings or get_settings()
    kind = settings.reranker
    if kind is RerankerKind.FAKE:
        return LexicalReranker()
    if kind is RerankerKind.NONE:
        return NoopReranker()
    if kind is RerankerKind.LLM:
        return LLMReranker(settings)
    return CrossEncoderReranker(settings.reranker_model)


def build_reranker_with_fallback(settings: Settings | None = None) -> Reranker:
    """Build the configured reranker; if it cannot load, log clearly and keep the RRF order."""
    try:
        reranker = build_reranker(settings)
        reranker.score("warm up", ["warm up"])
        return reranker
    except Exception as exc:
        log.warning("reranker unavailable, falling back to fused order: %s", exc)
        return NoopReranker()
