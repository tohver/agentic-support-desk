"""Chunk, contextualise, embed and index the knowledge base (incremental).

Usage:
    uv run python scripts/ingest.py                 # incremental, all tenants
    uv run python scripts/ingest.py --force         # re-embed everything
    uv run python scripts/ingest.py --no-context    # skip LLM contextual headers
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from sqlalchemy import select

from support_agent.compat import run
from support_agent.config import PROJECT_ROOT, Tier, get_settings
from support_agent.db import models as m
from support_agent.db.session import get_sessionmaker
from support_agent.llm import chat_model, embedding_identity, embeddings, resilient
from support_agent.rag.ingest import (
    CachedLLMContextualizer,
    ChunkContext,
    ingest_tenant,
    no_context,
)

CONTEXT_CACHE = PROJECT_ROOT / "data" / "derived" / "chunk_contexts.jsonl"


def make_contextualizer(cache: Path = CONTEXT_CACHE) -> CachedLLMContextualizer:
    # Written once and stored, so the large model: header quality decides retrieval quality.
    return CachedLLMContextualizer(
        lambda: resilient(
            chat_model(Tier.LARGE, temperature=None).with_structured_output(ChunkContext)
        ),
        cache,
    )


async def main(force: bool, with_context: bool) -> int:
    settings = get_settings()
    sf = get_sessionmaker()
    async with sf() as session:
        tenants = list(await session.scalars(select(m.Tenant.id)))
    identity = embedding_identity(settings)
    contextualizer = make_contextualizer() if with_context else None
    for tenant in tenants:
        stats = await ingest_tenant(
            sf, tenant, embeddings(settings), identity, contextualizer or no_context, force=force
        )
        print(f"{tenant}: {stats}")
    if contextualizer:
        contextualizer.save()
        c = contextualizer
        print(f"contextual headers: {c.hits} cached, {c.misses} generated")
    print(f"embedding identity: {identity}")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no-context", action="store_true")
    a = parser.parse_args()
    sys.exit(run(main(a.force, not a.no_context)))
