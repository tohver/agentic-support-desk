"""LLM/embedding-based evaluation suites. Writes reports/eval_<date>.md and .json.

Usage:
    uv run python scripts/eval.py --suite retrieval
    uv run python scripts/eval.py --suite retrieval --rows dense,hybrid,hybrid_rerank

Retrieval suite: ablation over the pipeline stages on data/eval/retrieval.jsonl.
Rows 'dense_raw_1536' and 'dense_hdr_1536' are exact in-memory searches over 1536-d float vectors
(the index stores 512-d halfvec); every other row runs against PostgreSQL.
Metrics are document-level: a ranked list of unique articles is compared with the labels.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import select

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from support_agent.compat import run
from support_agent.config import PROJECT_ROOT, Tier, get_settings
from support_agent.db import models as m
from support_agent.db.session import get_sessionmaker
from support_agent.evaluation.metrics import (
    mean,
    ndcg_at_k,
    percentile,
    recall_at_k,
    reciprocal_rank,
)
from support_agent.llm import chat_model, embedding_identity, embeddings, resilient
from support_agent.rag.chunking import count_tokens
from support_agent.rag.query import StandaloneQuestion, standalone_question
from support_agent.rag.rerank import CrossEncoderReranker, NoopReranker, Reranker
from support_agent.rag.retrieval import RetrievalConfig, Retriever

EVAL_DIR = PROJECT_ROOT / "data" / "eval"
REPORTS = PROJECT_ROOT / "reports"
CACHE = PROJECT_ROOT / ".cache" / "eval"

ROWS: dict[str, dict[str, Any]] = {
    "dense_raw_1536": {"label": "1. dense only, chunk text, 1536-d float (exact)"},
    "dense_hdr_1536": {"label": "2. dense + contextual headers, 1536-d float (exact)"},
    "dense": {
        "label": "3. dense + headers, 512-d halfvec, HNSW",
        "cfg": RetrievalConfig(use_sparse=False, use_rerank=False),
    },
    "sparse": {
        "label": "   (sparse only, full-text)",
        "cfg": RetrievalConfig(use_dense=False, use_rerank=False),
    },
    "hybrid": {
        "label": "4. hybrid (dense + sparse, RRF)",
        "cfg": RetrievalConfig(use_rerank=False),
    },
    "dense_rerank": {
        "label": "   (dense + rerank, no sparse)",
        "cfg": RetrievalConfig(use_sparse=False),
        "reranker": "cross-encoder/ms-marco-MiniLM-L6-v2",
    },
    "hybrid_rerank": {
        "label": "5. hybrid + rerank (MiniLM-L6 cross-encoder)",
        "cfg": RetrievalConfig(),
        "reranker": "cross-encoder/ms-marco-MiniLM-L6-v2",
    },
    "hybrid_rerank_bge": {
        "label": "5b. hybrid + rerank (bge-reranker-base)",
        "cfg": RetrievalConfig(),
        "reranker": "BAAI/bge-reranker-base",
    },
    "hybrid_rewrite": {
        "label": "6a. hybrid + query rewrite",
        "cfg": RetrievalConfig(use_rerank=False),
        "rewrite": True,
    },
    "hybrid_rerank_rewrite": {
        "label": "6. hybrid + rerank (MiniLM) + query rewrite",
        "cfg": RetrievalConfig(),
        "reranker": "cross-encoder/ms-marco-MiniLM-L6-v2",
        "rewrite": True,
    },
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def unique_slugs(slugs: list[str]) -> list[str]:
    out: list[str] = []
    for s in slugs:
        if s not in out:
            out.append(s)
    return out


async def cached_embed(texts: list[str], dims: int, tag: str) -> np.ndarray:
    settings = get_settings().model_copy(update={"embedding_dimensions": dims})
    key = hashlib.sha256(json.dumps([settings.embedding_model, dims, texts]).encode()).hexdigest()[
        :16
    ]
    path = CACHE / f"{tag}_{dims}_{key}.npy"
    if path.exists():
        return np.load(path)
    vectors = await embeddings(settings).aembed_documents(texts)
    arr = np.asarray(vectors, dtype=np.float32)
    arr /= np.linalg.norm(arr, axis=1, keepdims=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(path, arr)
    return arr


async def rewrite_queries(items: list[dict[str, Any]]) -> tuple[dict[str, str], float]:
    model = resilient(chat_model(Tier.SMALL).with_structured_output(StandaloneQuestion))
    out: dict[str, str] = {}
    latencies: list[float] = []

    async def one(it: dict[str, Any]) -> None:
        t = time.perf_counter()
        out[it["id"]] = await standalone_question(
            model, [tuple(h) for h in it["history"]], it["query"]
        )
        latencies.append((time.perf_counter() - t) * 1000)

    await asyncio.gather(*(one(it) for it in items if it["history"]))
    return out, percentile(latencies, 50)


def score(ranked: dict[str, list[str]], items: list[dict[str, Any]]) -> dict[str, float]:
    rows = [it for it in items if it["relevant_docs"]]
    res = {
        "recall@1": mean([recall_at_k(ranked[it["id"]], it["relevant_docs"], 1) for it in rows]),
        "recall@5": mean([recall_at_k(ranked[it["id"]], it["relevant_docs"], 5) for it in rows]),
        "recall@10": mean([recall_at_k(ranked[it["id"]], it["relevant_docs"], 10) for it in rows]),
        "mrr": mean([reciprocal_rank(ranked[it["id"]], it["relevant_docs"]) for it in rows]),
        "ndcg@10": mean([ndcg_at_k(ranked[it["id"]], it["relevant_docs"]) for it in rows]),
        "n": float(len(rows)),
    }
    return res


def by_type(
    ranked: dict[str, list[str]], items: list[dict[str, Any]]
) -> dict[str, dict[str, float]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        if it["relevant_docs"]:
            groups[it["type"]].append(it)
    return {t: score(ranked, g) for t, g in sorted(groups.items())}


async def run_retrieval(rows: list[str]) -> dict[str, Any]:
    settings = get_settings()
    items = load_jsonl(EVAL_DIR / "retrieval.jsonl")
    sf = get_sessionmaker()
    identity = embedding_identity(settings)
    slug_of: dict[int, str] = {}
    async with sf() as session:
        chunks = (
            await session.execute(
                select(m.Chunk.id, m.Chunk.text, m.Chunk.contextual_header, m.Document.slug)
                .join(m.Document)
                .where(m.Chunk.deleted_at.is_(None), m.Chunk.tenant_id == "pulsefit")
                .order_by(m.Chunk.id)
            )
        ).all()
    for cid, _, _, slug in chunks:
        slug_of[cid] = slug
    chunk_slugs = [c[3] for c in chunks]

    # query embeddings computed once (512-d for the index rows, 1536-d for the exact rows)
    raw_queries = [it["query"] for it in items]
    rewrites, rewrite_p50 = ({}, 0.0)
    if any(ROWS[r].get("rewrite") for r in rows):
        rewrites, rewrite_p50 = await rewrite_queries(items)
    rewritten = [rewrites.get(it["id"], it["query"]) for it in items]
    t0 = time.perf_counter()
    q512 = await cached_embed(raw_queries, settings.embedding_dimensions, "queries")
    q512_rw = await cached_embed(rewritten, settings.embedding_dimensions, "queries_rw")
    embed_batch_ms = (time.perf_counter() - t0) * 1000

    results: dict[str, Any] = {}
    rankings: dict[str, dict[str, list[str]]] = {}
    for row in rows:
        spec = ROWS[row]
        print(f"  running {row} ...", flush=True)
        ranked: dict[str, list[str]] = {}
        lat: list[float] = []
        unans_top: list[float] = []
        ans_top: list[float] = []
        if row.startswith("dense_") and row.endswith("_1536"):
            texts = [c[1] if row == "dense_raw_1536" else f"{c[2]}\n\n{c[1]}" for c in chunks]
            cv = await cached_embed(texts, 1536, f"chunks_{row}")
            qv = await cached_embed(raw_queries, 1536, "queries")
            for it, q in zip(items, qv, strict=True):
                t = time.perf_counter()
                sims = cv @ q
                top = np.argsort(-sims)[:30]
                lat.append((time.perf_counter() - t) * 1000)
                ranked[it["id"]] = unique_slugs([chunk_slugs[i] for i in top])[:10]
        else:
            reranker: Reranker = NoopReranker()
            if spec.get("reranker"):
                reranker = CrossEncoderReranker(spec["reranker"])
            cfg: RetrievalConfig = spec["cfg"]
            cfg = RetrievalConfig(**{**cfg.__dict__, "final_k": 10})
            retr = Retriever(sf, embeddings(settings), reranker, "pulsefit", identity, cfg)
            use_rw = bool(spec.get("rewrite"))
            vecs = q512_rw if use_rw else q512
            # warm-up (model load, connection pool)
            await retr.retrieve(
                "warm up", query_embedding=list(map(float, vecs[0])), use_cache=False
            )
            for it, vec in zip(items, vecs, strict=True):
                query = rewrites.get(it["id"], it["query"]) if use_rw else it["query"]
                res = await retr.retrieve(
                    query, query_embedding=list(map(float, vec)), use_cache=False
                )
                lat.append(res.timings_ms["total"] - res.timings_ms.get("embed", 0.0))
                ranked[it["id"]] = res.ranked_slugs[:10]
                if spec.get("reranker"):
                    (ans_top if it["relevant_docs"] else unans_top).append(res.top_score)
        metrics = score(ranked, items)
        metrics["search_p50_ms"] = percentile(lat, 50)
        metrics["search_p95_ms"] = percentile(lat, 95)
        entry: dict[str, Any] = {
            "label": spec["label"],
            "metrics": metrics,
            "by_type": by_type(ranked, items),
        }
        if ans_top:
            entry["top_score_answerable_p50"] = percentile(ans_top, 50)
            entry["top_score_unanswerable"] = sorted(round(s, 4) for s in unans_top)
        results[row] = entry
        rankings[row] = ranked

    q_tokens = mean([float(count_tokens(q)) for q in raw_queries])
    return {
        "suite": "retrieval",
        "dataset": {
            "file": "data/eval/retrieval.jsonl",
            "queries": len(items),
            "answerable": sum(1 for it in items if it["relevant_docs"]),
            "reviewed": sum(1 for it in items if it.get("reviewed")),
        },
        "config": {"embedding": identity, "chunks": len(chunks)},
        "rows": results,
        "costs": {
            "query_tokens_avg": q_tokens,
            "embed_calls_per_query": 1,
            "rewrite_calls_per_followup": 1,
            "rewrite_p50_ms": rewrite_p50,
            "query_embed_batch_ms_total": embed_batch_ms,
        },
        "misses": {
            row: [
                it["id"]
                for it in items
                if it["relevant_docs"]
                and not recall_at_k(rankings[row][it["id"]], it["relevant_docs"], 5)
            ]
            for row in rankings
        },
    }


def render_retrieval(res: dict[str, Any], previous: dict[str, Any] | None) -> str:
    ds = res["dataset"]
    lines = [
        "## Retrieval",
        "",
        f"Data set: `{ds['file']}`: {ds['queries']} queries, {ds['answerable']} answerable, "
        f"{ds['reviewed']} manually reviewed. Index: {res['config']['chunks']} chunks, "
        f"embeddings `{res['config']['embedding']}`. Document-level metrics.",
        "",
        "| Pipeline | Recall@1 | Recall@5 | Recall@10 | MRR | nDCG@10 | search p50 / p95 (ms) |",
        "|---|---|---|---|---|---|---|",
    ]
    for entry in res["rows"].values():
        mt = entry["metrics"]
        lines.append(
            f"| {entry['label']} | {mt['recall@1']:.3f} | **{mt['recall@5']:.3f}** | "
            f"{mt['recall@10']:.3f} | **{mt['mrr']:.3f}** | {mt['ndcg@10']:.3f} | "
            f"{mt['search_p50_ms']:.1f} / {mt['search_p95_ms']:.1f} |"
        )
    lines += [
        "",
        "Search latency excludes the query embedding call (computed once, "
        f"~{res['costs']['query_tokens_avg']:.0f} tokens per query); rows 1-2 are in-memory "
        "numpy searches, so their latency is not comparable with the database rows.",
        "",
    ]
    # per type for the best rows
    lines += [
        "### Recall@5 by query type",
        "",
        "| Pipeline | " + " | ".join(next(iter(res["rows"].values()))["by_type"]) + " |",
        "|---|" + "---|" * len(next(iter(res["rows"].values()))["by_type"]),
    ]
    for row, entry in res["rows"].items():
        cells = " | ".join(f"{v['recall@5']:.2f}" for v in entry["by_type"].values())
        lines.append(f"| {row} | {cells} |")
    lines.append("")
    for row, entry in res["rows"].items():
        if "top_score_unanswerable" in entry:
            lines.append(
                f"- `{row}`: median top rerank score on answerable queries "
                f"{entry['top_score_answerable_p50']:.3f}; on unanswerable queries "
                f"{entry['top_score_unanswerable']} (input for the evidence gate in M6)."
            )
    if previous and "rows" in previous:
        lines += ["", "### Change against the previous report", ""]
        for row, entry in res["rows"].items():
            old = previous["rows"].get(row)
            if old:
                d5 = entry["metrics"]["recall@5"] - old["metrics"]["recall@5"]
                dm = entry["metrics"]["mrr"] - old["metrics"]["mrr"]
                lines.append(f"- `{row}`: Recall@5 {d5:+.3f}, MRR {dm:+.3f}")
    return "\n".join(lines) + "\n"


def previous_report(suite: str, today: str) -> dict[str, Any] | None:
    files = sorted(p for p in REPORTS.glob("eval_*.json") if p.stem != f"eval_{today}")
    for path in reversed(files):
        data = json.loads(path.read_text(encoding="utf-8"))
        if suite in data:
            return dict(data[suite])
    return None


async def main(suite: str, rows: list[str]) -> int:
    today = datetime.now(UTC).strftime("%Y-%m-%d")
    REPORTS.mkdir(exist_ok=True)
    json_path = REPORTS / f"eval_{today}.json"
    data: dict[str, Any] = (
        json.loads(json_path.read_text(encoding="utf-8")) if json_path.exists() else {}
    )
    if suite == "retrieval":
        settings = get_settings()
        print(f"retrieval suite, model profile {settings.model_profile.value}")
        res = await run_retrieval(rows)
        res["generated_at"] = datetime.now(UTC).isoformat(timespec="seconds")
        res["model_profile"] = settings.model_profile.value
        prev = previous_report("retrieval", today)
        old = data.get("retrieval")
        if old and old.get("dataset") == res["dataset"]:  # partial re-run: merge rows
            merged = {**old["rows"], **res["rows"]}
            res["rows"] = {k: merged[k] for k in ROWS if k in merged}
            res["misses"] = {**old.get("misses", {}), **res["misses"]}
        data["retrieval"] = res
        data.setdefault("_rendered", {})["retrieval"] = render_retrieval(res, prev)
    json_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md = [f"# Evaluation report {today}", ""]
    md += [data["_rendered"][s] for s in sorted(data.get("_rendered", {}))]
    (REPORTS / f"eval_{today}.md").write_text("\n".join(md), encoding="utf-8")
    print(data["_rendered"][suite])
    print(f"report: reports/eval_{today}.md")
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--suite", choices=["retrieval"], required=True)
    p.add_argument("--rows", default=",".join(ROWS), help="comma-separated ablation rows")
    a = p.parse_args()
    sys.exit(run(main(a.suite, [r.strip() for r in a.rows.split(",") if r.strip()])))
