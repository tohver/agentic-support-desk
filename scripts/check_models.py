"""Call every configured model once and report the active profile (never the key).

Usage:
    uv run python scripts/check_models.py              # active MODEL_PROFILE
    uv run python scripts/check_models.py --profile openai

Also detects features the endpoint may not support (structured output via JSON schema,
reduced embedding dimensions, local reranker) and prints the fallback that will be used.
Exit code 0 when chat models and embeddings work.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time

from pydantic import BaseModel

from support_agent.config import Settings, Tier
from support_agent.llm import chat_model, describe, embeddings


class Ping(BaseModel):
    ok: bool
    word: str


async def check_chat(tier: Tier, settings: Settings) -> bool:
    try:
        model = chat_model(tier, settings=settings)
        t0 = time.perf_counter()
        reply = await model.ainvoke("Reply with the single word OK.")
        dt = time.perf_counter() - t0
        print(f"  [ok]   chat {tier.value:<5} {dt:5.2f}s -> {reply.text[:40]!r}")
    except Exception as exc:
        print(f"  [FAIL] chat {tier.value:<5} {type(exc).__name__}: {str(exc)[:200]}")
        return False
    for method in ("json_schema", "function_calling"):
        try:
            structured = model.with_structured_output(Ping, method=method)
            result = await structured.ainvoke("Return ok=true and word='pong'.")
            assert isinstance(result, Ping)
            print(f"  [ok]   structured output ({method})")
            break
        except Exception as exc:
            print(f"  [warn] structured output ({method}) unsupported: {str(exc)[:120]}")
    # The account agent asks for a tool call on every step (tool_choice="any"; the factory turns
    # it into "auto" for models that reject a forced choice, e.g. Claude 5.x).
    try:
        tooled = model.bind_tools([Ping], tool_choice="any")
        msg = await tooled.ainvoke("Call the Ping tool with ok=true and word='pong'.")
        assert getattr(msg, "tool_calls", None), "no tool call returned"
        print("  [ok]   tool calling")
    except Exception as exc:
        print(f"  [FAIL] tool calling {type(exc).__name__}: {str(exc)[:200]}")
        print(
            "         hint: gpt-5.x needs OPENAI_USE_RESPONSES_API=true for tools with reasoning "
            "(or REASONING_EFFORT_*=none)"
        )
        return False
    return True


async def check_embeddings(settings: Settings) -> bool:
    try:
        emb = embeddings(settings)
        t0 = time.perf_counter()
        vecs = await emb.aembed_documents(["hello world", "reset my password"])
        dt = time.perf_counter() - t0
        dims = len(vecs[0])
        status = "ok" if dims == settings.embedding_dimensions else "FAIL"
        expected = settings.embedding_dimensions
        print(f"  [{status}]   embeddings {dt:5.2f}s dims={dims} (expected {expected})")
        return status == "ok"
    except Exception as exc:
        print(f"  [FAIL] embeddings {type(exc).__name__}: {str(exc)[:200]}")
        return False


def check_reranker(settings: Settings) -> None:
    try:
        from support_agent.rag.rerank import build_reranker

        reranker = build_reranker(settings)
        t0 = time.perf_counter()
        scores = reranker.score("how do I reset my password", ["Reset your password", "Gym hours"])
        dt = time.perf_counter() - t0
        rounded = [round(s, 3) for s in scores]
        print(f"  [ok]   reranker {reranker.name} {dt:5.2f}s scores={rounded}")
    except Exception as exc:
        print(
            f"  [warn] reranker unavailable ({type(exc).__name__}: {str(exc)[:120]}); "
            "retrieval falls back to the fused (RRF) order"
        )


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", help="override MODEL_PROFILE for this check")
    parser.add_argument("--skip-reranker", action="store_true")
    args = parser.parse_args()
    if args.profile:
        os.environ["MODEL_PROFILE"] = args.profile
    settings = Settings()

    print("Active configuration (no secrets):")
    for key, value in describe(settings).items():
        print(f"  {key:<20} {value}")
    print("Checks:")
    results = await asyncio.gather(
        check_chat(Tier.SMALL, settings),
        check_chat(Tier.LARGE, settings),
        check_embeddings(settings),
    )
    if not args.skip_reranker:
        check_reranker(settings)
    ok = all(results)
    key = settings.openai_api_key
    voc_key_in_openai = bool(key and key.get_secret_value().startswith("voc-"))
    if not ok and settings.model_profile == "openai" and voc_key_in_openai:
        print("  hint: OPENAI_API_KEY holds a Vocareum proxy key; use MODEL_PROFILE=vocareum.")
    print("RESULT:", "all required checks passed" if ok else "some required checks FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
