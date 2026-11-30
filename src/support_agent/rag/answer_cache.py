"""Semantic answer cache for generic knowledge answers (03 §7).

A sent knowledge answer is reused for a later question whose standalone query embedding is at
least `min_similarity` similar, in the same tenant, knowledge-base version and reply language.
A hit skips retrieval, the answer model and the groundedness check.

What may be cached is decided by the caller (`knowledge` node) and by `cacheable_text`: only the
first message of a ticket (no conversation context), only answers the pipeline decided to send,
never account answers. The customer's first name is stored as a placeholder and filled in for the
next customer; an answer that still contains masked personal data is not stored.

In-process (one API worker in the demo, like the retrieval caches); entries expire after
`ttl_s` and the oldest are evicted beyond `size`.
"""

from __future__ import annotations

import re
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import numpy as np

NAME = "{first_name}"
_MASKED = re.compile(r"\[(?:EMAIL|PHONE|IBAN|CARD)\]")


@dataclass(frozen=True)
class CachedAnswer:
    template: str  # answer text with the customer's first name as a placeholder
    payload: dict[str, Any]  # citations, confidence, evidence... as the node stored them
    similarity: float = 1.0

    def text_for(self, first_name: str | None) -> str:
        if first_name:
            return self.template.replace(NAME, first_name)
        return self.template.replace(f" {NAME}", "").replace(NAME, "")


def cacheable_text(answer: str, first_name: str | None) -> str | None:
    """The answer as a template, or None if it must not be shared with other customers."""
    if _MASKED.search(answer):
        return None
    if first_name and len(first_name) >= 2:
        answer = re.sub(rf"\b{re.escape(first_name)}\b", NAME, answer)
    return answer


@dataclass
class _Entry:
    key: tuple[str, int, str]
    vector: np.ndarray
    answer: CachedAnswer
    created: float


class AnswerCache:
    def __init__(self, min_similarity: float = 0.97, ttl_s: float = 3600.0, size: int = 1000):
        self.min_similarity = min_similarity
        self.ttl_s = ttl_s
        self.size = size
        self._entries: OrderedDict[int, _Entry] = OrderedDict()
        self._next = 0
        self.hits = self.misses = self.stores = 0

    @staticmethod
    def _unit(vector: list[float]) -> np.ndarray:
        v = np.asarray(vector, dtype=np.float32)
        norm = float(np.linalg.norm(v))
        return v / norm if norm else v

    def _expire(self, now: float) -> None:
        stale = [k for k, e in self._entries.items() if now - e.created > self.ttl_s]
        for k in stale:
            del self._entries[k]

    def lookup(
        self, tenant: str, kb_version: int, language: str, vector: list[float]
    ) -> CachedAnswer | None:
        now = time.monotonic()
        self._expire(now)
        key = (tenant, kb_version, language)
        q = self._unit(vector)
        best: tuple[float, int] | None = None
        for idx, entry in self._entries.items():
            if entry.key != key or entry.vector.shape != q.shape:
                continue
            sim = float(entry.vector @ q)
            if sim >= self.min_similarity and (best is None or sim > best[0]):
                best = (sim, idx)
        if best is None:
            self.misses += 1
            return None
        self.hits += 1
        self._entries.move_to_end(best[1])
        hit = self._entries[best[1]].answer
        return CachedAnswer(hit.template, hit.payload, round(best[0], 4))

    def store(
        self,
        tenant: str,
        kb_version: int,
        language: str,
        vector: list[float],
        template: str,
        payload: dict[str, Any],
    ) -> None:
        self._entries[self._next] = _Entry(
            (tenant, kb_version, language),
            self._unit(vector),
            CachedAnswer(template, payload),
            time.monotonic(),
        )
        self._next += 1
        self.stores += 1
        while len(self._entries) > self.size:
            self._entries.popitem(last=False)

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0
