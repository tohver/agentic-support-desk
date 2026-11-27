"""Structure-aware Markdown chunking.

1. Split on headings (`##`, `###`), keeping the heading path as `section_path`.
2. Sections shorter than `min_tokens` are merged into the following section (a lone sentence
   carries too little meaning for a vector of its own).
3. Sections longer than `max_tokens` are split on paragraph/sentence boundaries with ~15 % overlap.

Every chunk keeps a `parent_text` (the whole article when it fits `parent_max_tokens`, otherwise the
section) for parent-section expansion at answer time: match on small units, answer from the parent.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from functools import lru_cache

import tiktoken

_HEADING = re.compile(r"^(#{1,3})\s+(.*)$")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


@lru_cache(maxsize=1)
def _encoder() -> tiktoken.Encoding:
    return tiktoken.get_encoding("o200k_base")


def count_tokens(text: str) -> int:
    return len(_encoder().encode(text))


@dataclass(frozen=True)
class ChunkDraft:
    ordinal: int
    section_path: str
    text: str
    parent_text: str
    token_count: int

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(f"{self.section_path}\n{self.text}".encode()).hexdigest()


@dataclass
class _Section:
    path: list[str]
    lines: list[str]

    @property
    def text(self) -> str:
        return "\n".join(self.lines).strip()


def _sections(content: str) -> tuple[str, list[_Section]]:
    title = ""
    sections: list[_Section] = [_Section(["Overview"], [])]
    path: list[str] = []
    for line in content.splitlines():
        match = _HEADING.match(line)
        if match:
            level, heading = len(match.group(1)), match.group(2).strip()
            if level == 1:
                title = heading
                continue
            path = [*path[: level - 2], heading]
            sections.append(_Section(list(path), []))
        else:
            sections[-1].lines.append(line)
    return title, [s for s in sections if s.text]


def _join_paths(a: list[str], b: list[str]) -> list[str]:
    """Path of two merged sections: shared prefix + 'A + B'."""
    i = 0
    while i < min(len(a), len(b)) - 1 and a[i] == b[i]:
        i += 1
    return [*a[:i], " + ".join([" > ".join(a[i:]), " > ".join(b[i:])])]


def _split_long(text: str, max_tokens: int, overlap_ratio: float) -> list[str]:
    units: list[str] = []
    for para in re.split(r"\n\s*\n", text):
        units.extend(_SENTENCE.split(para) if count_tokens(para) > max_tokens else [para])
    pieces: list[str] = []
    current: list[str] = []
    for unit in units:
        candidate = "\n".join([*current, unit])
        if current and count_tokens(candidate) > max_tokens:
            pieces.append("\n".join(current))
            # carry the tail of the previous piece as overlap
            overlap: list[str] = []
            budget = int(max_tokens * overlap_ratio)
            for prev in reversed(current):
                if count_tokens("\n".join([prev, *overlap])) > budget:
                    break
                overlap.insert(0, prev)
            current = [*overlap, unit]
        else:
            current.append(unit)
    if current:
        pieces.append("\n".join(current))
    return pieces


def chunk_markdown(
    content: str,
    *,
    max_tokens: int = 400,
    min_tokens: int = 50,
    overlap_ratio: float = 0.15,
    parent_max_tokens: int = 900,
) -> tuple[str, list[ChunkDraft]]:
    """Return (document title, chunks)."""
    title, sections = _sections(content)
    # merge short sections forward (the last one backwards)
    merged: list[_Section] = []
    carry: _Section | None = None
    for sec in sections:
        if carry is not None:
            path = sec.path if carry.path == ["Overview"] else _join_paths(carry.path, sec.path)
            sec = _Section(path, [carry.text, "", *sec.lines])
            carry = None
        if count_tokens(sec.text) < min_tokens:
            carry = sec
            continue
        merged.append(sec)
    if carry is not None:
        if merged:
            last = merged[-1]
            merged[-1] = _Section(_join_paths(last.path, carry.path), [*last.lines, "", carry.text])
        else:
            merged.append(carry)

    whole = content.strip()
    article_fits = count_tokens(whole) <= parent_max_tokens
    drafts: list[ChunkDraft] = []
    for sec in merged:
        section_path = " > ".join(sec.path)
        parent = whole if article_fits else sec.text
        for piece in _split_long(sec.text, max_tokens, overlap_ratio):
            drafts.append(
                ChunkDraft(
                    ordinal=len(drafts),
                    section_path=section_path,
                    text=piece.strip(),
                    parent_text=parent,
                    token_count=count_tokens(piece),
                )
            )
    return title, drafts
