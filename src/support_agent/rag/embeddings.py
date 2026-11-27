"""Embedding implementations that do not need an API: deterministic fakes and local models.

API-based embeddings are built in `support_agent.llm`; this module holds no keys.
"""

from __future__ import annotations

import hashlib
import itertools
import math
import re
from typing import Any

from langchain_core.embeddings import Embeddings

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class HashingEmbeddings(Embeddings):
    """Deterministic bag-of-words hashing embeddings (unit-normalised).

    Texts sharing words get similar vectors, which is enough for deterministic tests of the
    retrieval wiring without any API call.
    """

    def __init__(self, dimensions: int = 512) -> None:
        self.dimensions = dimensions

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dimensions
        tokens = _TOKEN_RE.findall(text.lower())
        features = tokens + [f"{a}_{b}" for a, b in itertools.pairwise(tokens)]
        for feat in features:
            digest = hashlib.blake2b(feat.encode(), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dimensions
            sign = 1.0 if digest[4] & 1 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class LocalEmbeddings(Embeddings):
    """sentence-transformers embeddings (e.g. BGE), loaded lazily on first use."""

    def __init__(self, model_name: str, dimensions: int | None = None) -> None:
        self.model_name = model_name
        self.dimensions = dimensions
        self._model: Any = None

    def _get(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, truncate_dim=self.dimensions)
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self._get().encode(texts, normalize_embeddings=True, batch_size=64)
        return [list(map(float, v)) for v in vectors]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]
