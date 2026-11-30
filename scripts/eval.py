"""LLM/embedding-based evaluation suites. Writes reports/eval_<date>.md and .json.

Usage:
    uv run python scripts/eval.py --suite retrieval
    uv run python scripts/eval.py --suite retrieval --rows dense,hybrid,hybrid_rerank
    uv run python scripts/eval.py --suite routing            # classifier + routing rules
    uv run python scripts/eval.py --suite answers            # knowledge answers + calibration
    uv run python scripts/eval.py --suite answers --reuse    # re-score the last run, no API calls

Retrieval suite: ablation over the pipeline stages on data/eval/retrieval.jsonl.
Rows 'dense_raw_1536' and 'dense_hdr_1536' are exact in-memory searches over 1536-d float vectors
(the index stores 512-d halfvec); every other row runs against PostgreSQL.
Metrics are document-level: a ranked list of unique articles is compared with the labels.

Routing and answers suites record one run (reports/runs/<suite>_<date>.jsonl, committed), which
`scripts/calibrate.py` fits on (calibration split). Reported metrics use the test split and the
thresholds in config/calibration.json.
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
from support_agent.graph.nodes.preprocess import detect_language
from support_agent.llm import chat_model, describe, embedding_identity, embeddings, resilient
from support_agent.rag.chunking import count_tokens
from support_agent.rag.confidence import load_calibration
from support_agent.rag.embeddings import LocalEmbeddings
from support_agent.rag.query import StandaloneQuestion, needs_rewrite, standalone_question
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
    # I-5: the pruned full-text query (default) against the plain OR query of every lexeme
    "sparse_full": {
        "label": "   (sparse only, every query lexeme)",
        "cfg": RetrievalConfig(use_dense=False, use_rerank=False, sparse_max_df=None),
    },
    "hybrid_full": {
        "label": "   (hybrid, sparse with every query lexeme)",
        "cfg": RetrievalConfig(use_rerank=False, sparse_max_df=None),
    },
    "hybrid_rerank_full": {
        "label": "   (hybrid + rerank, sparse with every query lexeme)",
        "cfg": RetrievalConfig(sparse_max_df=None),
        "reranker": "cross-encoder/ms-marco-MiniLM-L6-v2",
    },
    "hybrid_rerank_df20": {
        "label": "   (hybrid + rerank, sparse: rarest 6 lexemes with df <= 20 %)",
        "cfg": RetrievalConfig(sparse_max_df=0.20, sparse_max_terms=6),
        "reranker": "cross-encoder/ms-marco-MiniLM-L6-v2",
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
    identity = embedding_identity(settings)  # model + dims: a new model never reads old vectors
    key = hashlib.sha256(json.dumps([identity, texts]).encode()).hexdigest()[:16]
    path = CACHE / f"{tag}_{dims}_{key}.npy"
    if path.exists():
        return np.load(path)
    emb = embeddings(settings)
    if tag.startswith("queries") and isinstance(emb, LocalEmbeddings):
        vectors = [emb.embed_query(t) for t in texts]  # the model's query prompt, as in production
    else:
        vectors = await emb.aembed_documents(texts)
    arr = np.asarray(vectors, dtype=np.float32)
    arr /= np.linalg.norm(arr, axis=1, keepdims=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(path, arr)
    return arr


async def rewrite_queries(items: list[dict[str, Any]]) -> tuple[dict[str, str], float]:
    """The production query builder's rewrite: follow-ups, other languages, long messages."""
    model = resilient(chat_model(Tier.SMALL).with_structured_output(StandaloneQuestion))
    kb_language = get_settings().kb_language
    out: dict[str, str] = {}
    latencies: list[float] = []
    sem = asyncio.Semaphore(8)

    async def one(it: dict[str, Any]) -> None:
        history = [tuple(h) for h in it["history"]]
        language = detect_language(it["query"])
        if not needs_rewrite(history, language, kb_language, it["query"]):
            return
        translate = kb_language if language not in (None, kb_language) else None
        async with sem:
            t = time.perf_counter()
            out[it["id"]] = await standalone_question(
                model, history, it["query"], translate_to=translate
            )
            latencies.append((time.perf_counter() - t) * 1000)

    await asyncio.gather(*(one(it) for it in items))
    return out, percentile(latencies, 50) if latencies else 0.0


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


def gate_stats(
    tops: dict[str, float], items: list[dict[str, Any]], threshold: float
) -> dict[str, Any]:
    """How many queries reach the evidence gate (top re-rank score >= threshold).

    Recall says whether the article is among the candidates; the gate decides whether an answer
    is attempted at all. A vocabulary gap shows up here first (I-17).
    """
    answerable = [it for it in items if it["relevant_docs"]]
    unanswerable = [it for it in items if not it["relevant_docs"]]
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in answerable:
        groups[it["type"]].append(it)

    def share(group: list[dict[str, Any]]) -> float:
        return mean([1.0 if tops[it["id"]] >= threshold else 0.0 for it in group])

    return {
        "threshold": threshold,
        "answerable_pass": share(answerable),
        "unanswerable_pass": share(unanswerable),
        "unanswerable_n": len(unanswerable),
        "by_type": {t: share(g) for t, g in sorted(groups.items())},
    }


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
    evidence_gate = load_calibration(settings.calibration_file).evidence_min_score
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
        tops: dict[str, float] = {}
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
                    tops[it["id"]] = res.top_score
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
            entry["gate"] = gate_stats(tops, items, evidence_gate)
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
    gated = {row: e["gate"] for row, e in res["rows"].items() if "gate" in e}
    if gated:
        first = next(iter(gated.values()))
        types = list(first["by_type"])
        lines += [
            "",
            f"### Evidence gate (top re-rank score >= {first['threshold']})",
            "",
            "Share of queries that reach answer generation. Answerable: higher is better; "
            f"unanswerable ({first['unanswerable_n']} queries): lower is better (the confidence "
            "model and the groundedness check still stand behind the gate).",
            "",
            "| Pipeline | answerable | unanswerable | " + " | ".join(types) + " |",
            "|---|---|---|" + "---|" * len(types),
        ]
        for row, g in gated.items():
            cells = " | ".join(f"{g['by_type'].get(t, 0.0):.2f}" for t in types)
            lines.append(
                f"| {row} | **{g['answerable_pass']:.3f}** | {g['unanswerable_pass']:.3f} | "
                f"{cells} |"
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


# --------------------------------------------------------------------- routing and answers


RUNS = REPORTS / "runs"


def latest_run(suite: str) -> Path:
    # dated runs only (resumable partial files hold a subset and are named after the models)
    runs = sorted(r for r in RUNS.glob(f"{suite}_20*.jsonl") if ".partial" not in r.name)
    if not runs:
        raise SystemExit(f"no recorded {suite} run in {RUNS}; run without --reuse first")
    return runs[-1]


def save_run(suite: str, today: str, rows: list[dict[str, Any]]) -> Path:
    RUNS.mkdir(parents=True, exist_ok=True)
    path = RUNS / f"{suite}_{today}.jsonl"
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    return path


def graph_deps() -> Any:
    from support_agent.graph.deps import GraphDeps

    return GraphDeps.from_settings(get_settings(), get_sessionmaker())


def split_of(rows: list[Any], split: str) -> list[Any]:
    return [r for r in rows if r.item["split"] == split]


async def run_routing(reuse: bool, today: str) -> dict[str, Any]:
    from support_agent.evaluation.routing import RoutingRecord, record_routing, routing_metrics

    deps = graph_deps()
    cal = deps.calibration
    if reuse:
        path = latest_run("routing")
        records = [RoutingRecord.from_json(r) for r in load_jsonl(path)]
    else:
        items = load_jsonl(EVAL_DIR / "routing.jsonl")
        t0 = time.perf_counter()
        records = await record_routing(deps, items)
        print(f"  recorded {len(records)} tickets in {time.perf_counter() - t0:.0f}s")
        path = save_run("routing", today, [r.to_json() for r in records])
    max_turns = deps.settings.max_turns_per_ticket
    return {
        "suite": "routing",
        "run": path.relative_to(PROJECT_ROOT).as_posix(),
        "calibration": {
            "method": cal.method,
            "classifier_min_confidence": cal.classifier_min_confidence,
            "fitted_at": cal.fitted_at,
        },
        "test": routing_metrics(
            split_of(records, "test"), cal.classifier_min_confidence, max_turns
        ),
        "calibration_split": routing_metrics(
            split_of(records, "calibration"), cal.classifier_min_confidence, max_turns
        ),
        "all": routing_metrics(records, cal.classifier_min_confidence, max_turns),
    }


def pct(x: float) -> str:
    return f"{x:.3f}"


def render_routing(res: dict[str, Any]) -> str:
    t, c, a = res["test"], res["calibration_split"], res["all"]
    lines = [
        "## Routing",
        "",
        f"Data set: `data/eval/routing.jsonl` ({a['n']} tickets; test split {t['n']}). Run: "
        f"`{res['run']}`. Classifier threshold {res['calibration']['classifier_min_confidence']}"
        f" ({res['calibration']['method']}).",
        "",
        "| Split | n | Route accuracy | Escalation precision | Escalation recall | "
        "Issue-type accuracy | Classifier failures |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, mt in (("**test**", t), ("calibration", c), ("all", a)):
        lines.append(
            f"| {name} | {mt['n']} | **{pct(mt['accuracy'])}** | "
            f"{pct(mt['escalation_precision'])} | {pct(mt['escalation_recall'])} | "
            f"{pct(mt['issue_type_accuracy'])} | {mt['classifier_failures']} |"
        )
    routes = list(t["confusion"])
    lines += [
        "",
        "Confusion matrix (test; rows = expected, columns = decided):",
        "",
        "| expected \\ decided | " + " | ".join(routes) + " |",
        "|---|" + "---|" * len(routes),
    ]
    for exp, row in t["confusion"].items():
        lines.append(f"| {exp} | " + " | ".join(str(row[r]) for r in routes) + " |")
    lines += [
        "",
        "Accuracy by expected rule (all tickets): "
        + ", ".join(f"`{k}` {v[0]}/{v[1]}" for k, v in a["by_rule"].items())
        + ".",
        "",
        "By group (all tickets): "
        + ", ".join(f"{k} {v[0]}/{v[1]}" for k, v in a["by_group"].items())
        + ".",
        "",
    ]
    if t["errors"]:
        lines += ["Errors on the test split:", ""]
        for e in t["errors"]:
            cls = e["classification"]
            detail = (
                f"issue {cls['issue_type']}, urgency {cls['urgency']}, sentiment "
                f"{cls['sentiment']}, complexity {cls['complexity']}, account action "
                f"{cls['requires_account_action']}, human {cls['human_requested']}, confidence "
                f"{cls['confidence']}"
                if isinstance(cls, dict)
                else str(cls)
            )
            lines.append(
                f'- `{e["id"]}` "{e["text"][:90]}": expected {e["expected"]}, got '
                f"{e['got']} ({detail})"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def keep_item(item: dict[str, Any], skip_languages: set[str], kinds: set[str] | None) -> bool:
    """Run filter (budget): drop some languages or question kinds from the answers suite."""
    if item.get("language") in skip_languages:
        return False
    return kinds is None or item["kind"] in kinds


async def run_answers(
    reuse: bool,
    today: str,
    skip_languages: set[str] | None = None,
    kinds: set[str] | None = None,
) -> dict[str, Any]:
    from support_agent.evaluation.answers import (
        AnswerJudgement,
        AnswerRecord,
        answer_metrics,
        record_answers,
    )
    from support_agent.rag.confidence import Calibration

    deps = graph_deps()
    cal = deps.calibration
    skip = skip_languages or set()
    if reuse:
        path = latest_run("answers")
        records = [
            r
            for r in (AnswerRecord.from_json(d) for d in load_jsonl(path))
            if keep_item(r.item, skip, kinds)
        ]
    else:
        items = [it for it in load_jsonl(EVAL_DIR / "answers.jsonl") if keep_item(it, skip, kinds)]
        judge = resilient(
            chat_model(Tier.LARGE, temperature=None).with_structured_output(AnswerJudgement)
        )
        # Finished questions are appended to a partial file: an interrupted run (budget, network)
        # resumes without paying for them again. Records with an error are retried.
        # Named after the models: records from another model never resume into this run.
        models = describe(get_settings())
        tag = "_".join(str(models[f"model_{t.value}"]).split(":")[-1] for t in Tier)
        partial = RUNS / f"answers_{tag}.partial.jsonl"
        done = {
            r["item"]["id"]: AnswerRecord.from_json(r)
            for r in (load_jsonl(partial) if partial.exists() else [])
            if not r["error"]
        }
        todo = [it for it in items if it["id"] not in done]
        print(f"  {len(done)} questions resumed from {partial.name}, {len(todo)} to run")
        RUNS.mkdir(parents=True, exist_ok=True)

        def keep(record: AnswerRecord) -> None:
            if not record.error:
                with partial.open("a", encoding="utf-8", newline="\n") as f:
                    f.write(json.dumps(record.to_json(), ensure_ascii=False) + "\n")

        t0 = time.perf_counter()
        fresh = await record_answers(deps, judge, todo, on_record=keep)
        print(f"  recorded {len(fresh)} questions in {time.perf_counter() - t0:.0f}s")
        by_id = done | {r.item["id"]: r for r in fresh}
        records = [by_id[it["id"]] for it in items]
        path = save_run("answers", today, [r.to_json() for r in records])
        # A filtered run keeps the partial file: it also holds the skipped questions' records.
        if not any(r.error for r in records) and not skip and kinds is None:
            partial.unlink(missing_ok=True)
    test = split_of(records, "test")
    timings = {
        stage: [r.timings_ms[stage] for r in records if stage in r.timings_ms]
        for stage in ("rewrite", "retrieve", "answer", "grounding")
    }
    baseline = Calibration.provisional().model_copy(
        update={
            "answer_min_confidence": cal.answer_min_confidence,
            "evidence_min_score": cal.evidence_min_score,
        }
    )
    res = {
        "suite": "answers",
        "run": path.relative_to(PROJECT_ROOT).as_posix(),
        "filters": {"skip_languages": sorted(skip), "kinds": sorted(kinds) if kinds else None},
        "calibration": cal.model_dump(mode="json"),
        "test": answer_metrics(test, cal),
        "calibration_split": answer_metrics(split_of(records, "calibration"), cal),
        "baseline_uncalibrated_test": answer_metrics(test, baseline)["calibration"],
        "latency_ms": {
            k: {"p50": percentile(v, 50), "p95": percentile(v, 95), "n": len(v)}
            for k, v in timings.items()
        },
        "errors": [r.item["id"] for r in records if r.error],
    }
    res["reliability_png"] = plot_reliability(res, today)
    return res


def plot_reliability(res: dict[str, Any], today: str) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="#888", linewidth=1, label="perfect")
    for key, label, color in (
        ("test", "calibrated (test split)", "#1f6feb"),
        ("calibration_split", "calibrated (fit split)", "#8fb8f5"),
    ):
        bins = res[key]["calibration"]["bins"]
        if bins:
            ax.plot(
                [b["mean_confidence"] for b in bins],
                [b["accuracy"] for b in bins],
                marker="o",
                color=color,
                label=f"{label}, ECE {res[key]['calibration']['ece']:.3f}",
            )
            for b in bins:
                ax.annotate(
                    str(b["count"]),
                    (b["mean_confidence"], b["accuracy"]),
                    textcoords="offset points",
                    xytext=(4, -10),
                    fontsize=7,
                    color=color,
                )
    base = res["baseline_uncalibrated_test"]["bins"]
    if base:
        ax.plot(
            [b["mean_confidence"] for b in base],
            [b["accuracy"] for b in base],
            marker="s",
            color="#d29922",
            alpha=0.8,
            label="uncalibrated top score × groundedness (test), ECE "
            f"{res['baseline_uncalibrated_test']['ece']:.3f}",
        )
    ax.set_xlabel("predicted probability that the answer is correct")
    ax.set_ylabel("observed share of correct answers")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_title("Reliability diagram (knowledge answers)")
    ax.legend(loc="lower right", fontsize=7)
    fig.tight_layout()
    out = REPORTS / f"reliability_{today}.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out.relative_to(PROJECT_ROOT).as_posix()


def render_answers(res: dict[str, Any]) -> str:
    t, c = res["test"], res["calibration_split"]
    cal = res["calibration"]
    lines = [
        "## Knowledge answers and calibration",
        "",
        f"Data set: `data/eval/answers.jsonl` (test split: {t['n']} questions). Run: "
        f"`{res['run']}`. Confidence model: {cal['method']}"
        + (f", fitted {cal['fitted_at']}" if cal.get("fitted_at") else "")
        + f". Thresholds: evidence {cal['evidence_min_score']}, answer "
        f"{cal['answer_min_confidence']}.",
        "",
        "| Split | Answered | Faithfulness (N2) | Correctness | Required facts | Correct "
        "coverage | Escalation precision | Escalation recall | Abstention recall |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, mt in (("**test**", t), ("calibration", c)):
        lines.append(
            f"| {name} | {mt['answered']}/{mt['n']} | **{pct(mt['faithfulness'])}** | "
            f"{pct(mt['correctness'])} | {pct(mt['required_facts_recall'])} | "
            f"{pct(mt['coverage_correct'])} | {pct(mt['escalation_precision'])} | "
            f"{pct(mt['escalation_recall'])} | {pct(mt['abstention_recall'])} |"
        )
    lines += [
        "",
        "Decisions on the test split:",
        "",
        "| kind | answer | partial + hand-off | clarify | escalate | handoff | "
        "sent answers correct (partial: faithful) |",
        "|---|---|---|---|---|---|---|",
    ]
    for kind, row in t["actions"].items():
        sent, ok = t["sent_correct"].get(kind, [0, 0])
        lines.append(
            f"| {kind} | " + " | ".join(str(v) for v in row.values()) + f" | {ok}/{sent} |"
        )
    lines += ["", f"Wrong or unfaithful answers sent on the test split: **{t['wrong_sent']}**."]
    tc, base = t["calibration"], res["baseline_uncalibrated_test"]
    lines += [
        "",
        f"Calibration on the test split ({tc['n']} scored answers, {tc['positives']} correct): "
        f"ECE **{tc['ece']:.3f}**, Brier {tc['brier']:.3f}; uncalibrated baseline (top score × "
        f"groundedness) ECE {base['ece']:.3f}, Brier {base['brier']:.3f}.",
        "",
        f"![Reliability diagram]({Path(res['reliability_png']).name})",
        "",
        "Latency per stage (all questions, ms): "
        + ", ".join(
            f"{k} p50 {v['p50']:.0f} / p95 {v['p95']:.0f}"
            for k, v in res["latency_ms"].items()
            if v["n"]
        )
        + ".",
        "",
    ]
    if cal.get("rationale"):
        lines += ["How the thresholds were chosen:", ""]
        lines += [f"- `{k}`: {v}" for k, v in cal["rationale"].items()]
        lines.append("")
    if t["wrong_answers"]:
        lines += ["Answers judged wrong or unfaithful (test split, before the threshold):", ""]
        for w in t["wrong_answers"]:
            j = w["judge"] or {}
            lines.append(
                f"- `{w['id']}` {w['question'][:80]!r}: {j.get('comment', '')} "
                f"unsupported: {j.get('unsupported_claims', [])}"
            )
        lines.append("")
    if t["unanswerable_answered"]:
        lines.append(f"Unanswerable questions that were answered: {t['unanswerable_answered']}.")
        lines.append("")
    return "\n".join(lines) + "\n"


async def run_memory() -> dict[str, Any]:
    """Memory dedup on labelled summary pairs: embedding pre-filter + small-model check.

    Stage 1 (local): the highest similarity that keeps >= 95 % of the calibration duplicates.
    Stage 2 (small model, one call per candidate pair): the production `confirm_duplicates`.
    Embedding-only (best F1 on calibration) is reported for comparison.
    """
    from support_agent.evaluation.memory import choose_dedup_threshold, point, threshold_for_recall
    from support_agent.memory.consolidation import SameMemory, confirm_duplicates

    settings = get_settings()
    items = load_jsonl(EVAL_DIR / "memory_pairs.jsonl")
    emb = embeddings(settings)
    # as the store scores a new summary (b) against a stored one (a): query vs document
    docs = np.asarray(await emb.aembed_documents([it["a"] for it in items]), dtype=np.float32)
    queries = np.asarray([await emb.aembed_query(it["b"]) for it in items], dtype=np.float32)
    docs /= np.linalg.norm(docs, axis=1, keepdims=True)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    scores = [float(s) for s in (docs * queries).sum(axis=1)]
    labels = [bool(it["duplicate"]) for it in items]
    cal = [i for i, it in enumerate(items) if it["split"] == "calibration"]
    tst = [i for i, it in enumerate(items) if it["split"] == "test"]

    def pick(idx: list[int], values: list[Any]) -> list[Any]:
        return [values[i] for i in idx]

    prefilter = threshold_for_recall(pick(cal, scores), pick(cal, labels), 0.95)
    emb_only, _ = choose_dedup_threshold(pick(cal, scores), pick(cal, labels))
    judge = resilient(chat_model(Tier.SMALL).with_structured_output(SameMemory))
    sem = asyncio.Semaphore(6)

    async def confirmed(i: int) -> bool:
        if scores[i] < prefilter.threshold:
            return False
        async with sem:
            return await confirm_duplicates(judge, items[i]["b"], [items[i]["a"]]) == [0]

    final = list(await asyncio.gather(*(confirmed(i) for i in range(len(items)))))

    def two_stage(idx: list[int]) -> dict[str, float]:
        p = point([1.0 if final[i] else 0.0 for i in idx], pick(idx, labels), 0.5)
        return {"precision": p.precision, "recall": p.recall, "f1": p.f1}

    return {
        "suite": "memory",
        "dataset": {"file": "data/eval/memory_pairs.jsonl", "pairs": len(items)},
        "embedding": embedding_identity(settings),
        "small_model": describe(settings)["model_small"],
        "prefilter": prefilter.__dict__,
        "configured_prefilter": settings.memory_dedup_min_similarity,
        "prefilter_test": point(pick(tst, scores), pick(tst, labels), prefilter.threshold).__dict__,
        "embedding_only": emb_only.__dict__,
        "embedding_only_test": point(
            pick(tst, scores), pick(tst, labels), emb_only.threshold
        ).__dict__,
        "two_stage": {"calibration": two_stage(cal), "test": two_stage(tst)},
        "llm_calls": sum(1 for s in scores if s >= prefilter.threshold),
        "scores": {
            "duplicate": sorted(round(s, 3) for s, y in zip(scores, labels, strict=True) if y),
            "different": sorted(round(s, 3) for s, y in zip(scores, labels, strict=True) if not y),
        },
        "errors": [
            {"id": it["id"], "split": it["split"], "score": round(sc, 3), "duplicate": y}
            for it, sc, y, f in zip(items, scores, labels, final, strict=True)
            if f != y
        ],
    }


def render_memory(res: dict[str, Any]) -> str:
    pf, eo, eot = res["prefilter"], res["embedding_only"], res["embedding_only_test"]
    ts = res["two_stage"]

    def row(name: str, m: dict[str, float]) -> str:
        return f"| {name} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} |"

    lines = [
        "## Long-term memory: merging repeated ticket summaries",
        "",
        f"Data set: `{res['dataset']['file']}` ({res['dataset']['pairs']} labelled summary "
        f"pairs, half calibration, half test). Embeddings `{res['embedding']}`; similarity = "
        "cosine of the new summary's query embedding and the stored summary's document "
        "embedding (as the store computes it). Small model: "
        f"`{res['small_model']}`.",
        "",
        f"Stage 1 pre-filter: {pf['threshold']} (highest value keeping >= 95 % of the "
        f"calibration duplicates; configured: {res['configured_prefilter']}). Stage 2: the small "
        f"model confirms each candidate ({res['llm_calls']} of {res['dataset']['pairs']} pairs "
        "needed the call).",
        "",
        "| Method | Precision | Recall | F1 |",
        "|---|---|---|---|",
        row(f"embedding only, best F1 on calibration ({eo['threshold']}), test", eot),
        row("**two-stage, test**", ts["test"]),
        row("two-stage, calibration", ts["calibration"]),
        "",
        f"Similarity of duplicates: {res['scores']['duplicate']}",
        "",
        f"Similarity of different pairs: {res['scores']['different']}",
        "",
        f"Two-stage errors: {res['errors'] or 'none'}",
        "",
    ]
    return "\n".join(lines)


async def run_conversations(only: set[str] | None, today: str) -> dict[str, Any]:
    """Scripted conversations with real models on a throw-away copy of the database."""
    from support_agent.db.session import make_engine
    from support_agent.evaluation.conversations import (
        database_copy,
        load_scenarios,
        run_scenario,
        summarise,
    )
    from support_agent.graph.deps import GraphDeps
    from support_agent.graph.workflow import postgres_checkpointer
    from support_agent.memory.store import LongTermMemory, postgres_store

    scenarios = load_scenarios(EVAL_DIR / "conversations.yaml")
    if only:
        scenarios = [s for s in scenarios if s["id"] in only]
    records = []
    t0 = time.perf_counter()
    async with database_copy(get_settings()) as cfg:
        engine = make_engine(cfg.database_url)
        sf = get_sessionmaker(engine)
        deps = GraphDeps.from_settings(cfg, sf)
        async with postgres_checkpointer(cfg.psycopg_dsn) as saver, postgres_store(cfg) as store:
            memory = LongTermMemory(store, deps.small, sf, cfg, background=False)
            for scenario in scenarios:
                print(f"  {scenario['id']}: {scenario['title']}", flush=True)
                records.append(await run_scenario(deps, memory, saver, scenario))
        await engine.dispose()
    path = save_run("conversations", today, [r.to_json() for r in records])
    return {
        "suite": "conversations",
        "run": path.relative_to(PROJECT_ROOT).as_posix(),
        "seconds": round(time.perf_counter() - t0),
        "summary": summarise(records),
        "scenarios": [r.to_json() for r in records],
    }


def render_conversations(res: dict[str, Any]) -> str:
    s = res["summary"]
    lines = [
        "## Conversations",
        "",
        f"Data set: `data/eval/conversations.yaml` ({s['scenarios']} scenarios, real models, a "
        f"copy of the database). Run: `{res['run']}` ({res['seconds']} s).",
        "",
        f"Scenarios passed: **{s['passed']}/{s['scenarios']}**; checks passed "
        f"{s['checks_passed']}/{s['checks']}; long-term memory scenarios "
        f"**{s['memory_passed']}/{s['memory_scenarios']}**.",
        "",
        "| Scenario | Result | Failed checks |",
        "|---|---|---|",
    ]
    for r in res["scenarios"]:
        failed = [
            f"{c['name']}: {c['detail']}" for t in r["turns"] for c in t["checks"] if not c["ok"]
        ] + [f"{c['name']}: {c['detail']}" for c in r["memory_checks"] if not c["ok"]]
        if r["error"]:
            failed.append(f"error: {r['error'][:160]}")
        result = "pass" if r["passed"] else "**fail**"
        lines.append(f"| `{r['id']}` {r['title']} | {result} | {'; '.join(failed) or ''} |")
    if s["controls"]:
        lines += [
            "",
            "Same last ticket without long-term memory (control, not asserted):",
            "",
            "| Scenario | Preference used with memory | without memory |",
            "|---|---|---|",
        ]
        lines += [
            f"| `{c['id']}` | {'yes' if c['with_memory'] else 'no'} | "
            f"{'yes' if c['without_memory'] else 'no'} |"
            for c in s["controls"]
        ]
    lines.append("")
    return "\n".join(lines)


async def main(
    suite: str,
    rows: list[str],
    reuse: bool = False,
    skip_languages: set[str] | None = None,
    kinds: set[str] | None = None,
    only: set[str] | None = None,
    tag: str = "",
) -> int:
    # A tag keeps an experiment's report and runs apart from the day's main report.
    today = datetime.now(UTC).strftime("%Y-%m-%d") + (f"_{tag}" if tag else "")
    REPORTS.mkdir(exist_ok=True)
    json_path = REPORTS / f"eval_{today}.json"
    data: dict[str, Any] = (
        json.loads(json_path.read_text(encoding="utf-8")) if json_path.exists() else {}
    )
    if suite in ("routing", "answers"):
        settings = get_settings()
        print(f"{suite} suite, model profile {settings.model_profile.value}")
        res = (
            await run_routing(reuse, today)
            if suite == "routing"
            else await run_answers(reuse, today, skip_languages, kinds)
        )
        res["generated_at"] = datetime.now(UTC).isoformat(timespec="seconds")
        res["model_profile"] = settings.model_profile.value
        res["models"] = {k: v for k, v in describe(settings).items() if k != "base_url"}
        data[suite] = res
        render = render_routing if suite == "routing" else render_answers
        data.setdefault("_rendered", {})[suite] = render(res)
    if suite == "conversations":
        settings = get_settings()
        print(f"conversations suite, model profile {settings.model_profile.value}")
        res = await run_conversations(only, today)
        res["generated_at"] = datetime.now(UTC).isoformat(timespec="seconds")
        res["models"] = {k: v for k, v in describe(settings).items() if "base_url" not in k}
        data["conversations"] = res
        data.setdefault("_rendered", {})["conversations"] = render_conversations(res)
    if suite == "memory":
        res = await run_memory()
        res["generated_at"] = datetime.now(UTC).isoformat(timespec="seconds")
        data["memory"] = res
        data.setdefault("_rendered", {})["memory"] = render_memory(res)
    if suite == "retrieval":
        settings = get_settings()
        print(f"retrieval suite, model profile {settings.model_profile.value}")
        res = await run_retrieval(rows)
        res["generated_at"] = datetime.now(UTC).isoformat(timespec="seconds")
        res["model_profile"] = settings.model_profile.value
        prev = previous_report("retrieval", today)
        old = data.get("retrieval")
        same = old and old.get("dataset") == res["dataset"] and old.get("config") == res["config"]
        if same:  # partial re-run of the same data and index: merge rows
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
    p.add_argument(
        "--suite",
        choices=["retrieval", "routing", "answers", "memory", "conversations"],
        required=True,
    )
    p.add_argument("--rows", default=",".join(ROWS), help="comma-separated ablation rows")
    p.add_argument("--reuse", action="store_true", help="re-score the last recorded run")
    p.add_argument("--skip-languages", default="", help="answers: e.g. 'pl' (budget)")
    p.add_argument("--kinds", default="", help="answers: e.g. 'hard,unanswerable' (budget)")
    p.add_argument("--only", default="", help="conversations: scenario ids, e.g. 'm01,c03'")
    p.add_argument("--tag", default="", help="suffix for the report and run files")
    a = p.parse_args()
    rows = [r.strip() for r in a.rows.split(",") if r.strip()]
    skip = {s.strip() for s in a.skip_languages.split(",") if s.strip()}
    kinds = {k.strip() for k in a.kinds.split(",") if k.strip()} or None
    only = {o.strip() for o in a.only.split(",") if o.strip()} or None
    sys.exit(run(main(a.suite, rows, a.reuse, skip, kinds, only, a.tag)))
