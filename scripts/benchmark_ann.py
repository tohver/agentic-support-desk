"""HNSW vs exact (and IVFFlat) search benchmark in PostgreSQL + pgvector.

Synthetic, clustered 512-d vectors stored as halfvec (the production type). Ground truth is an exact
numpy search over the same float16 values. For each size and index configuration it measures
recall@10 against exact search, client-side p50/p95 latency, build time and index size, and plots
the recall-latency curve. A filtered-search test compares iterative index scans on and off.

Usage:
    uv run python scripts/benchmark_ann.py                     # 10k, 100k, 1M (default grid)
    uv run python scripts/benchmark_ann.py --sizes 10000 --queries 100
    uv run python scripts/benchmark_ann.py --quick-1m          # only the default build at 1M
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import psycopg
from pgvector import HalfVector
from pgvector.psycopg import register_vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from support_agent.config import PROJECT_ROOT, get_settings
from support_agent.evaluation.metrics import percentile

DIM = 512
K = 10
REPORTS = PROJECT_ROOT / "reports"
CHARTS = REPORTS / "ann"
EF_SEARCH = [10, 20, 40, 80, 160, 320, 640]
PROBES = [1, 2, 5, 10, 20, 50]
SEED = 11


@dataclass
class Point:
    ef_or_probes: int
    recall: float
    p50_ms: float
    p95_ms: float
    returned_avg: float = 10.0


@dataclass
class IndexRun:
    size: int
    kind: str  # hnsw | ivfflat
    params: dict[str, int]
    build_s: float
    index_mb: float
    curve: list[Point] = field(default_factory=list)


# ------------------------------------------------------------------------------ data


def clustered(n: int, rng: np.random.Generator, centroids: np.ndarray, noise: float) -> np.ndarray:
    """Points around random topic centroids, unit-normalised, rounded to float16 (halfvec)."""
    out = np.empty((n, DIM), dtype=np.float16)
    step = 50_000
    for start in range(0, n, step):
        m = min(step, n - start)
        idx = rng.integers(0, len(centroids), size=m)
        x = centroids[idx] + rng.normal(0, noise, size=(m, DIM)).astype(np.float32)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        out[start : start + m] = x.astype(np.float16)
    return out


def exact_topk(data: np.ndarray, queries: np.ndarray, k: int = K) -> np.ndarray:
    """Exact cosine top-k over the float16 values (as stored), computed in float32 chunks."""
    q = queries.astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    best_s = np.full((len(q), k), -np.inf, dtype=np.float32)
    best_i = np.zeros((len(q), k), dtype=np.int64)
    step = 100_000
    for start in range(0, len(data), step):
        block = data[start : start + step].astype(np.float32)
        block /= np.linalg.norm(block, axis=1, keepdims=True)
        sims = q @ block.T
        part = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        cand_s = np.take_along_axis(sims, part, axis=1)
        all_s = np.concatenate([best_s, cand_s], axis=1)
        all_i = np.concatenate([best_i, part + start], axis=1)
        order = np.argsort(-all_s, axis=1)[:, :k]
        best_s = np.take_along_axis(all_s, order, axis=1)
        best_i = np.take_along_axis(all_i, order, axis=1)
    return best_i + 1  # ids are 1-based in the table


# ------------------------------------------------------------------------------ database


def connect() -> psycopg.Connection[Any]:
    conn = psycopg.connect(get_settings().psycopg_dsn, autocommit=True)
    register_vector(conn)
    return conn


def load_table(
    conn: psycopg.Connection[Any], table: str, data: np.ndarray, tenants: np.ndarray | None
) -> float:
    t0 = time.perf_counter()
    conn.execute("CREATE SCHEMA IF NOT EXISTS bench")
    conn.execute(f"DROP TABLE IF EXISTS {table}")
    conn.execute(
        f"CREATE TABLE {table} (id bigint PRIMARY KEY, tenant text NOT NULL, "
        f"embedding halfvec({DIM}) NOT NULL)"
    )
    with (
        conn.cursor() as cur,
        cur.copy(f"COPY {table} (id, tenant, embedding) FROM STDIN WITH (FORMAT BINARY)") as copy,
    ):
        copy.set_types(["int8", "text", "halfvec"])
        for i, vec in enumerate(data, start=1):
            tenant = "b" if tenants is not None and tenants[i - 1] else "a"
            copy.write_row([i, tenant, HalfVector(vec)])
    conn.execute(f"ANALYZE {table}")
    return time.perf_counter() - t0


def build_index(
    conn: psycopg.Connection[Any], table: str, kind: str, params: dict[str, int]
) -> tuple[float, float]:
    index = table.split(".")[-1] + "_idx"  # index names cannot be schema-qualified
    conn.execute(f"DROP INDEX IF EXISTS bench.{index}")
    conn.execute("SET maintenance_work_mem = '3GB'")
    conn.execute("SET max_parallel_maintenance_workers = 7")
    with_ = ", ".join(f"{k} = {v}" for k, v in params.items())
    t0 = time.perf_counter()
    conn.execute(
        f"CREATE INDEX {index} ON {table} USING {kind} (embedding halfvec_cosine_ops) "
        f"WITH ({with_})"
    )
    build = time.perf_counter() - t0
    size = conn.execute(f"SELECT pg_relation_size('bench.{index}')").fetchone()
    assert size is not None
    return build, size[0] / 1024 / 1024


def run_queries(
    conn: psycopg.Connection[Any],
    table: str,
    queries: np.ndarray,
    truth: np.ndarray,
    setting: str,
    value: int,
    *,
    tenant: str | None = None,
    iterative: str = "off",
    exact: bool = False,
) -> Point:
    lat: list[float] = []
    hits = 0
    returned = 0
    where = "WHERE tenant = %(t)s" if tenant else ""
    sql = f"SELECT id FROM {table} {where} ORDER BY embedding <=> %(q)s LIMIT {K}"
    with conn.transaction():
        if exact:
            conn.execute("SET LOCAL enable_indexscan = off")
            conn.execute("SET LOCAL max_parallel_workers_per_gather = 4")
        else:
            conn.execute(f"SET LOCAL {setting} = {value}")
            if setting.startswith("hnsw"):
                conn.execute(f"SET LOCAL hnsw.iterative_scan = {iterative}")
        for _ in range(3):  # warm-up
            conn.execute(sql, {"q": HalfVector(queries[0]), "t": tenant}).fetchall()
        for qv, gold in zip(queries, truth, strict=True):
            t0 = time.perf_counter()
            ids = [r[0] for r in conn.execute(sql, {"q": HalfVector(qv), "t": tenant}).fetchall()]
            lat.append((time.perf_counter() - t0) * 1000)
            hits += len(set(ids) & set(gold.tolist()))
            returned += len(ids)
    return Point(
        value,
        hits / (len(queries) * K),
        percentile(lat, 50),
        percentile(lat, 95),
        returned / len(queries),
    )


# ------------------------------------------------------------------------------ report


def plot(runs: list[IndexRun], exact: dict[int, Point], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sizes = sorted({r.size for r in runs})
    fig, axes = plt.subplots(1, len(sizes), figsize=(5.2 * len(sizes), 4.2), squeeze=False)
    for ax, size in zip(axes[0], sizes, strict=True):
        for run in [r for r in runs if r.size == size]:
            label = f"{run.kind} " + ",".join(f"{k}={v}" for k, v in run.params.items())
            ax.plot(
                [p.p50_ms for p in run.curve],
                [p.recall for p in run.curve],
                marker="o",
                ms=3,
                label=label,
            )
        if size in exact:
            ax.axvline(
                exact[size].p50_ms,
                color="grey",
                ls="--",
                lw=1,
                label=f"exact scan p50 {exact[size].p50_ms:.0f} ms",
            )
        ax.set_xscale("log")
        ax.set_title(f"{size:,} vectors (512-d halfvec)")
        ax.set_xlabel("p50 latency per query (ms, log)")
        ax.set_ylabel("recall@10 vs exact")
        ax.set_ylim(0.5, 1.01)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


FTS_SQL = """
    WITH q AS (
        SELECT NULLIF(array_to_string(ARRAY(
            SELECT quote_literal(lex)
            FROM unnest(tsvector_to_array(to_tsvector('english', %(query)s))) AS lex
        ), ' | '), '') AS expr
    )
    SELECT c.id, ts_rank_cd(c.tsv, q.expr::tsquery, 32) AS rank
    FROM bench.fts c, q
    WHERE q.expr IS NOT NULL AND c.tsv @@ q.expr::tsquery
    ORDER BY rank DESC, c.id
    LIMIT 30
"""

# Same query, but only the rarest query lexemes (document frequency <= max_df) are kept, at most
# max_terms of them: the IDF idea from BM25 applied to the OR query.
FTS_PRUNED_SQL = """
    WITH lex AS (
        SELECT l AS lex, d.ndoc
        FROM unnest(tsvector_to_array(to_tsvector('english', %(query)s))) AS l
        LEFT JOIN bench.lexeme_df d ON d.word = l
    ), q AS (
        -- as in production (rag/retrieval.py): lexemes absent from the index are skipped
        SELECT NULLIF(array_to_string(ARRAY(
            SELECT quote_literal(lex) FROM lex
            WHERE ndoc BETWEEN 1 AND %(max_df)s ORDER BY ndoc, lex LIMIT %(max_terms)s
        ), ' | '), '') AS expr
    )
    SELECT c.id, ts_rank_cd(c.tsv, q.expr::tsquery, 32) AS rank
    FROM bench.fts c, q
    WHERE q.expr IS NOT NULL AND c.tsv @@ q.expr::tsquery
    ORDER BY rank DESC, c.id
    LIMIT 30
"""
PRUNE_VARIANTS = [(0.05, 4), (0.05, 6), (0.10, 4)]


def _time_queries(
    conn: psycopg.Connection[Any], sql: str, queries: list[str], **params: object
) -> tuple[float, float, int]:
    lat: list[float] = []
    empty = 0
    for q in queries[:3]:
        conn.execute(sql, {"query": q, **params}).fetchall()
    for q in queries:
        t = time.perf_counter()
        rows = conn.execute(sql, {"query": q, **params}).fetchall()
        lat.append((time.perf_counter() - t) * 1000)
        empty += not rows
    return percentile(lat, 50), percentile(lat, 95), empty


def fts_benchmark(conn: psycopg.Connection[Any], n: int) -> dict[str, Any]:
    """Full-text search (the production OR query) over n chunks built from the real KB texts."""
    texts = [r[0] for r in conn.execute("SELECT text FROM kb.chunks ORDER BY id").fetchall()]
    if not texts:
        return {}
    conn.execute("CREATE SCHEMA IF NOT EXISTS bench")
    conn.execute("DROP TABLE IF EXISTS bench.fts")
    conn.execute(
        "CREATE TABLE bench.fts (id bigint PRIMARY KEY, text text NOT NULL, "
        "tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED)"
    )
    rng = np.random.default_rng(SEED)
    vocab = sorted({w for t in texts for w in t.split() if w.isalpha() and len(w) > 3})
    with conn.cursor() as cur, cur.copy("COPY bench.fts (id, text) FROM STDIN") as copy:
        for i in range(n):  # each copy gets a few random extra words so rows are not identical
            extra = " ".join(rng.choice(vocab, size=5))
            copy.write_row([i + 1, f"{texts[i % len(texts)]} {extra}"])
    t0 = time.perf_counter()
    conn.execute("CREATE INDEX fts_gin ON bench.fts USING gin (tsv)")
    build = time.perf_counter() - t0
    conn.execute("ANALYZE bench.fts")
    eval_path = PROJECT_ROOT / "data" / "eval" / "retrieval.jsonl"
    queries = [json.loads(line)["query"] for line in eval_path.read_text("utf-8").splitlines()]
    p50, p95, empty = _time_queries(conn, FTS_SQL, queries)
    size = conn.execute("SELECT pg_relation_size('bench.fts_gin')").fetchone()
    out: dict[str, Any] = {
        "rows": n,
        "queries": len(queries),
        "gin_build_s": build,
        "gin_mb": (size[0] if size else 0) / 1024 / 1024,
        "p50_ms": p50,
        "p95_ms": p95,
        "empty": empty,
        "pruned": [],
    }
    print(f"  full-text {n:,} chunks: p50 {p50:.1f} ms, p95 {p95:.1f} ms")
    t0 = time.perf_counter()
    conn.execute("DROP TABLE IF EXISTS bench.lexeme_df")
    conn.execute(
        "CREATE TABLE bench.lexeme_df AS "
        "SELECT word, ndoc FROM ts_stat('SELECT tsv FROM bench.fts')"
    )
    conn.execute("ALTER TABLE bench.lexeme_df ADD PRIMARY KEY (word)")
    out["df_stats_s"] = time.perf_counter() - t0
    for share, terms in PRUNE_VARIANTS:
        p50, p95, empty = _time_queries(
            conn, FTS_PRUNED_SQL, queries, max_df=int(n * share), max_terms=terms
        )
        out["pruned"].append(
            {
                "max_df_share": share,
                "max_terms": terms,
                "p50_ms": p50,
                "p95_ms": p95,
                "empty": empty,
            }
        )
        print(
            f"  pruned df<={share:.0%} top{terms}: p50 {p50:.1f} ms, p95 {p95:.1f} ms, "
            f"no match {empty}"
        )
    conn.execute("DROP TABLE bench.lexeme_df")
    conn.execute("DROP TABLE bench.fts")
    return out


def render(
    runs: list[IndexRun],
    exact: dict[int, Point],
    filtered: list[dict[str, Any]],
    meta: dict[str, Any],
    chart: str,
    fts: dict[str, Any] | None = None,
) -> str:
    lines = [
        f"# ANN benchmark {meta['date']}",
        "",
        f"PostgreSQL {meta['pg']} + pgvector {meta['pgvector']} in Docker "
        f"(host with {meta['cpus']} logical CPUs). "
        f"Synthetic clustered {DIM}-d vectors ({meta['clusters']} topic centroids), stored as "
        f"halfvec; {meta['queries']} held-out queries; recall@{K} against an exact numpy search "
        "over the same float16 values. Latency is client-side (psycopg, binary parameters) per "
        "query, sequential.",
        "",
        f"![recall vs latency]({chart})",
        "",
        "## Exact search (sequential scan, no index)",
        "",
        "| Vectors | p50 ms | p95 ms |",
        "|---|---|---|",
    ]
    for size, p in sorted(exact.items()):
        lines.append(f"| {size:,} | {p.p50_ms:.1f} | {p.p95_ms:.1f} |")
    lines += [
        "",
        "## Index builds",
        "",
        "| Vectors | Index | Params | Build (s) | Size (MB) |",
        "|---|---|---|---|---|",
    ]
    for r in runs:
        params = ", ".join(f"{k}={v}" for k, v in r.params.items())
        lines.append(f"| {r.size:,} | {r.kind} | {params} | {r.build_s:.1f} | {r.index_mb:.0f} |")
    lines += ["", "## Recall and latency", ""]
    for r in runs:
        params = ", ".join(f"{k}={v}" for k, v in r.params.items())
        knob = "ef_search" if r.kind == "hnsw" else "probes"
        lines += [
            f"**{r.size:,} vectors, {r.kind} ({params})**",
            "",
            f"| {knob} | recall@10 | p50 ms | p95 ms |",
            "|---|---|---|---|",
        ]
        lines += [
            f"| {p.ef_or_probes} | {p.recall:.3f} | {p.p50_ms:.2f} | {p.p95_ms:.2f} |"
            for p in r.curve
        ]
        lines.append("")
    if filtered:
        lines += [
            "## Filtered search (WHERE tenant = 'b', 10 % of rows)",
            "",
            "| Vectors | Mode | rows returned (of 10) | recall@10 | p50 ms |",
            "|---|---|---|---|---|",
        ]
        for f in filtered:
            lines.append(
                f"| {f['size']:,} | {f['mode']} | {f['returned']:.1f} | "
                f"{f['recall']:.3f} | {f['p50_ms']:.2f} |"
            )
        lines.append("")
    if fts:
        lines += [
            f"## Full-text search at {fts['rows']:,} chunks",
            "",
            f"The production OR-query over {fts['rows']:,} chunks built from the real "
            "knowledge-base texts (each with 5 random extra words), GIN index "
            f"({fts['gin_mb']:.0f} MB, built in {fts['gin_build_s']:.1f} s); "
            f"{fts['queries']} queries from the retrieval eval set.",
            "",
            "| Query | p50 ms | p95 ms | queries with no match |",
            "|---|---|---|---|",
            f"| OR of all query lexemes (current production) | {fts['p50_ms']:.1f} | "
            f"{fts['p95_ms']:.1f} | {fts.get('empty', 0)} |",
        ]
        for v in fts.get("pruned", []):
            lines.append(
                f"| rarest ≤ {v['max_terms']} lexemes with document frequency ≤ "
                f"{v['max_df_share']:.0%} | {v['p50_ms']:.1f} | {v['p95_ms']:.1f} | {v['empty']} |"
            )
        lines += [
            "",
            "Common words (member, class, membership, ...) match most rows, and ranking all of "
            "them dominates the cost. Keeping only rare query terms (the IDF idea of BM25) cuts "
            "the cost by an order of magnitude; the document-frequency table "
            f"(`ts_stat`) took {fts.get('df_stats_s', 0):.1f} s to build. Ranking quality of the "
            "pruned query cannot be judged on this corpus (it repeats 261 texts), so it must be "
            "checked on the retrieval evaluation set before use.",
            "",
        ]
    lines += [
        "## How to read these numbers",
        "",
        "* The vectors are synthetic (Gaussian noise around topic centroids). Real embeddings "
        "have a different, less regular structure, so absolute recall values transfer only "
        "roughly; the shape of the trade-off and the relative cost of the settings are what "
        "this shows.",
        "* Recall depends on the data's structure, not only its size: at 10k vectors (~5 per "
        "topic) the nearest neighbours are spread over many topics at similar distances, which "
        "is harder for any ANN index than 100k (~50 per topic). IVFFlat is especially sensitive "
        "to how well its lists match the clusters (with 300 topics it looked perfect at "
        "probes=1, an artefact that disappeared with 2000 topics).",
        "* Latency includes the client round trip (~0.4 ms on this machine), so sub-millisecond "
        "differences are noise.",
        "",
    ]
    return "\n".join(lines)


# ------------------------------------------------------------------------------ main


def rerun_fts_only() -> int:
    date = datetime.now(UTC).strftime("%Y-%m-%d")
    json_path = REPORTS / f"ann_benchmark_{date}.json"
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    runs = [IndexRun(**{**r, "curve": [Point(**p) for p in r["curve"]]}) for r in raw["runs"]]
    exact = {int(k): Point(**v) for k, v in raw["exact"].items()}
    raw["fts"] = fts_benchmark(connect(), 100_000)
    chart = f"ann/recall_latency_{date}.png"
    report = render(runs, exact, raw["filtered"], raw["meta"], chart, raw["fts"])
    (REPORTS / f"ann_benchmark_{date}.md").write_text(report + "\n", encoding="utf-8")
    json_path.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")
    print(f"report: reports/ann_benchmark_{date}.md")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="10000,100000,1000000")
    ap.add_argument("--queries", type=int, default=200)
    ap.add_argument("--quick-1m", action="store_true", help="only the default build at 1M")
    ap.add_argument("--clusters", type=int, default=2000, help="topic centroids in the data")
    ap.add_argument("--keep", action="store_true", help="keep the bench tables")
    ap.add_argument(
        "--fts-only", action="store_true", help="re-run only the full-text part of today's report"
    )
    args = ap.parse_args()
    if args.fts_only:
        return rerun_fts_only()
    sizes = [int(s) for s in args.sizes.split(",")]
    rng = np.random.default_rng(SEED)
    clusters = args.clusters
    centroids = rng.normal(0, 1, size=(clusters, DIM)).astype(np.float32)
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
    noise = 0.045  # within-topic cosine ~0.5-0.6, like real embeddings of related texts

    conn = connect()
    pg = conn.execute("SHOW server_version").fetchone()
    ext = conn.execute("SELECT extversion FROM pg_extension WHERE extname='vector'").fetchone()
    runs: list[IndexRun] = []
    exact: dict[int, Point] = {}
    filtered: list[dict[str, Any]] = []
    queries = clustered(args.queries, rng, centroids, noise)

    for size in sizes:
        table = f"bench.vec_{size}"
        print(f"\n== {size:,} vectors")
        data = clustered(size, np.random.default_rng(SEED + size), centroids, noise)
        tenants = np.random.default_rng(SEED).random(size) < 0.10
        t0 = time.perf_counter()
        truth = exact_topk(data, queries)
        print(f"  ground truth {time.perf_counter() - t0:.1f}s")
        print(f"  load {load_table(conn, table, data, tenants):.1f}s")
        n_exact = min(args.queries, 50 if size >= 1_000_000 else args.queries)
        exact[size] = run_queries(
            conn, table, queries[:n_exact], truth[:n_exact], "", 0, exact=True
        )
        print(f"  exact p50 {exact[size].p50_ms:.1f} ms (recall {exact[size].recall:.3f})")

        grid = [{"m": 16, "ef_construction": 64}]
        if size <= 100_000:
            grid = [{"m": m, "ef_construction": efc} for m in (8, 16, 32) for efc in (64, 128)]
        elif not args.quick_1m:
            grid.append({"m": 32, "ef_construction": 128})
        for params in grid:
            build, mb = build_index(conn, table, "hnsw", params)
            run = IndexRun(size, "hnsw", params, build, mb)
            run.curve = [
                run_queries(conn, table, queries, truth, "hnsw.ef_search", ef) for ef in EF_SEARCH
            ]
            runs.append(run)
            best = next((p for p in run.curve if p.recall >= 0.95), None)
            summary = (
                f"recall>=0.95 at ef_search={best.ef_or_probes}, p50 {best.p50_ms:.2f} ms"
                if best
                else f"recall 0.95 NOT reached (max {max(p.recall for p in run.curve):.3f})"
            )
            print(f"  hnsw {params}: build {build:.1f}s, {mb:.0f} MB; {summary}")

        # filtered search on the default HNSW config (m=16, ef_construction=64)
        if size <= 100_000:
            build_index(conn, table, "hnsw", {"m": 16, "ef_construction": 64})
            b_ids = np.nonzero(tenants)[0]
            truth_b = b_ids[exact_topk(data[b_ids], queries) - 1] + 1
            for mode in ("off", "relaxed_order"):
                p = run_queries(
                    conn, table, queries, truth_b, "hnsw.ef_search", 40, tenant="b", iterative=mode
                )
                filtered.append(
                    {
                        "size": size,
                        "mode": f"iterative_scan={mode}",
                        "returned": p.returned_avg,
                        "recall": p.recall,
                        "p50_ms": p.p50_ms,
                    }
                )
                print(f"  filtered {mode}: returned {p.returned_avg:.1f}, recall {p.recall:.3f}")

        if size == 100_000:  # IVFFlat for comparison
            lists = int(size / 1000)
            build, mb = build_index(conn, table, "ivfflat", {"lists": lists})
            run = IndexRun(size, "ivfflat", {"lists": lists}, build, mb)
            run.curve = [
                run_queries(conn, table, queries, truth, "ivfflat.probes", pr) for pr in PROBES
            ]
            runs.append(run)
            print(f"  ivfflat lists={lists}: build {build:.1f}s, {mb:.0f} MB")
        if not args.keep:
            conn.execute(f"DROP TABLE {table}")

    fts = fts_benchmark(conn, 100_000) if 100_000 in sizes else None
    date = datetime.now(UTC).strftime("%Y-%m-%d")
    meta = {
        "date": date,
        "pg": pg[0] if pg else "?",
        "pgvector": ext[0] if ext else "?",
        "cpus": str(os.cpu_count()),
        "clusters": clusters,
        "queries": args.queries,
    }
    chart = CHARTS / f"recall_latency_{date}.png"
    plot(runs, exact, chart)
    report = render(runs, exact, filtered, meta, f"ann/{chart.name}", fts)
    (REPORTS / f"ann_benchmark_{date}.md").write_text(report + "\n", encoding="utf-8")
    raw = {
        "meta": meta,
        "exact": {k: asdict(v) for k, v in exact.items()},
        "runs": [asdict(r) for r in runs],
        "filtered": filtered,
        "fts": fts,
    }
    (REPORTS / f"ann_benchmark_{date}.json").write_text(
        json.dumps(raw, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\nreport: reports/ann_benchmark_{date}.md")

    return 0


if __name__ == "__main__":
    sys.exit(main())
