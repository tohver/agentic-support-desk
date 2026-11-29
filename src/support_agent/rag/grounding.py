"""Groundedness check: which sentences of an answer are supported by the cited sources.

Code splits the answer into sentences and computes the share; a small model only judges each
numbered sentence. The share is one feature of the calibrated confidence model (03 §6).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field

SYSTEM = """You check a customer-support answer against its sources. For EVERY numbered sentence,
decide whether it is supported:
- supported = every fact in it (numbers, prices, fees, deadlines, conditions, places, steps) is
  stated in the sources or follows directly from them;
- sentences without factual claims (greetings, thanks, empathy, offers to help, a question to the
  customer) are supported;
- a fact that is plausible but not in the sources is NOT supported.
The answer may be in another language than the sources; judge the meaning."""

_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[A-ZÀ-ÝĄĆĘŁŃÓŚŹŻ0-9])")
_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")


class SentenceVerdict(BaseModel):
    n: int = Field(description="sentence number")
    supported: bool
    issue: str = Field("", description="if not supported: the unsupported fact, in a few words")


class GroundingCheck(BaseModel):
    verdicts: list[SentenceVerdict]


@dataclass(frozen=True)
class GroundingResult:
    share: float  # supported sentences / sentences
    sentences: int
    unsupported: list[str]  # "sentence -> issue", for logs and reports


def split_sentences(text: str) -> list[str]:
    """Deterministic sentence split (also splits bullet lists); empty parts are dropped."""
    lines = (_BULLET.sub("", line).strip() for line in text.splitlines())
    parts = (p.strip() for line in lines for p in _SPLIT.split(line))
    return [p for p in parts if len(p) > 1]


def _prompt(sentences: Sequence[str], sources: Sequence[str]) -> str:
    numbered = "\n".join(f"{i}. {s}" for i, s in enumerate(sentences, 1))
    src = "\n\n".join(f"[{i}] {s}" for i, s in enumerate(sources, 1))
    return f"Sources:\n{src}\n\nAnswer sentences:\n{numbered}"


def grounding_result(sentences: Sequence[str], check: GroundingCheck) -> GroundingResult:
    """Missing verdicts count as unsupported (fail closed)."""
    by_n = {v.n: v for v in check.verdicts}
    unsupported = [
        f"{s} -> {by_n[i].issue if i in by_n else 'no verdict'}"
        for i, s in enumerate(sentences, 1)
        if i not in by_n or not by_n[i].supported
    ]
    n = len(sentences)
    return GroundingResult(
        share=(n - len(unsupported)) / n if n else 0.0, sentences=n, unsupported=unsupported
    )


async def check_groundedness(
    model: Runnable[Any, Any], answer: str, sources: Sequence[str]
) -> GroundingResult:
    """`model` is a chat model with `.with_structured_output(GroundingCheck)` applied."""
    sentences = split_sentences(answer)
    if not sentences:
        return GroundingResult(share=0.0, sentences=0, unsupported=["empty answer"])
    check = await model.ainvoke([SystemMessage(SYSTEM), HumanMessage(_prompt(sentences, sources))])
    if not isinstance(check, GroundingCheck):
        raise TypeError(f"unexpected grounding output {type(check).__name__}")
    return grounding_result(sentences, check)
