"""Latency and cost per route with real models: p50/p95 per route and node, cost per ticket.

    uv run python scripts/benchmark_latency.py                    # full workload, writes a report
    uv run python scripts/benchmark_latency.py --no-prompt-cache  # baseline for the comparison
    uv run python scripts/benchmark_latency.py --limit 5          # smoke run

Every message opens a new ticket and goes through `AppServices` (the API's service layer, without
HTTP) on a throw-away copy of the database, one at a time. A confirmation request is declined, so
nothing changes. Long-term memory consolidation runs in the background as in production; it is
drained after each ticket, so its cost is counted per ticket but not in the reply latency.

Workload (test splits only): every single-message ticket of `data/eval/routing.jsonl`, the
answerable English questions of `data/eval/answers.jsonl`, and the same questions again on new
tickets (repeat pass: answer, retrieval and prompt caches warm).

Writes `reports/performance_<date>[_nocache].md/.json` and the per-turn records to
`reports/runs/performance_<date>[_nocache].jsonl`.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import statistics
import sys
import time
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from support_agent.api.service import AppServices, ConfirmationExpiredError
from support_agent.auth import Identity
from support_agent.compat import use_selector_loop_policy
from support_agent.config import PROJECT_ROOT, get_settings
from support_agent.db.session import get_sessionmaker, make_engine
from support_agent.evaluation.conversations import database_copy
from support_agent.evaluation.metrics import percentile
from support_agent.graph.deps import GraphDeps
from support_agent.graph.workflow import FAN_OUT, build_graph, postgres_checkpointer
from support_agent.llm import describe
from support_agent.memory.store import LongTermMemory, postgres_store
from support_agent.observability.tracing import (
    LlmCall,
    NodeSpan,
    TurnTrace,
    Usage,
    default_pricing,
    flush_langfuse,
)

EVAL = PROJECT_ROOT / "data" / "eval"
REPORTS = PROJECT_ROOT / "reports"
DEFAULT_CUSTOMER = "cus_0001"  # anonymous routing tickets: the API always has an identity


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def workload(limit: int | None) -> list[dict[str, Any]]:
    routing = [
        r for r in load_jsonl(EVAL / "routing.jsonl") if r["split"] == "test" and not r["history"]
    ]
    answers = [
        a
        for a in load_jsonl(EVAL / "answers.jsonl")
        if a["split"] == "test" and a["kind"] == "answerable" and a["language"] == "en"
    ]
    if limit:
        routing, answers = routing[:limit], answers[:limit]
    items = [
        {
            "id": r["id"],
            "set": "routing",
            "text": r["text"],
            "customer": r["customer_id"] or DEFAULT_CUSTOMER,
            "expected": r["expected_route"],
        }
        for r in routing
    ]
    for p in ("first", "repeat"):
        items += [
            {
                "id": f"{a['id']}:{p}",
                "set": f"answers_{p}",
                "text": a["question"],
                "customer": "cus_0002",
                "expected": "knowledge",
            }
            for a in answers
        ]
    return items


def stats(values: list[float], digits: int = 3) -> dict[str, float]:
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "p50": round(percentile(values, 50), digits),
        "p95": round(percentile(values, 95), digits),
        "mean": round(statistics.fmean(values), digits),
    }


def cost_stats(values: list[float]) -> dict[str, float]:
    return stats(values, digits=6)


@dataclasses.dataclass
class Record:
    id: str
    set: str
    expected: str
    kind: str  # "message" or "confirm"
    handled_by: str
    outcome: str
    seconds: float
    first_event_seconds: float | None
    trace: TurnTrace | None = None

    def to_json(self) -> dict[str, Any]:
        out = dataclasses.asdict(self) | {"trace": self.trace.to_dict() if self.trace else None}
        return out

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> Record:
        """Rebuild a record from a runs file (node spans keep their duration only)."""
        t = d.get("trace")
        trace = None
        if t:
            trace = TurnTrace(t["trace_id"])
            trace.nodes = [NodeSpan(n, 0.0, sec) for n, sec in t["nodes"].items()]
            trace.llm_calls = [
                LlmCall(
                    c["node"],
                    c["model"],
                    0.0,
                    c["seconds"],
                    Usage(**c["usage"]),
                    c["cost_usd"],
                    c["error"],
                )
                for c in t["llm_calls"]
            ]
        fields = {f.name for f in dataclasses.fields(cls)} - {"trace"}
        return cls(**{k: v for k, v in d.items() if k in fields}, trace=trace)


async def run(
    items: list[dict[str, Any]], prompt_cache: bool
) -> tuple[list[Record], dict[str, Any]]:
    base = get_settings().model_copy(update={"prompt_cache": prompt_cache})
    records: list[Record] = []
    caches: dict[str, Any] = {}
    async with database_copy(base) as cfg:
        engine = make_engine(cfg.database_url)
        sf = get_sessionmaker(engine)
        deps = GraphDeps.from_settings(cfg, sf)
        async with postgres_checkpointer(cfg.psycopg_dsn) as saver, postgres_store(cfg) as store:
            memory = LongTermMemory(store, deps.small, sf, cfg)
            deps = dataclasses.replace(deps, memory=memory)
            pending: list[tuple[TurnTrace, dict[str, Any]]] = []
            svc = AppServices(
                settings=cfg,
                graph=build_graph(deps, saver),
                session_factory=sf,
                now=deps.now,
                memory=memory,
                trace_sink=lambda trace, body: pending.append((trace, body)),
            )
            # warm-up: model load, connections (not recorded)
            who = Identity(cfg.default_tenant, DEFAULT_CUSTOMER)
            ticket = await svc.create_ticket(who, "chat", "warm-up")
            async for _ in svc.message_events(who, ticket, "Hi!", None):
                pass
            pending.clear()

            pass_stats: dict[str, dict[str, tuple[int, int]]] = {}
            current_set = None
            for n, item in enumerate(items, 1):
                if item["set"] != current_set:
                    if current_set is not None:
                        pass_stats[current_set] = cache_counts(deps)
                    current_set = item["set"]
                who = Identity(cfg.default_tenant, item["customer"])
                ticket = await svc.create_ticket(who, "chat", None)
                result: dict[str, Any] = {}
                try:
                    async for name, data in svc.message_events(who, ticket, item["text"], None):
                        if name == "result":
                            result = data
                    if result.get("outcome") == "awaiting_confirmation":
                        call_id = (result.get("confirmation") or {}).get("tool_call_id")
                        async for _event in svc.confirm_events(who, ticket, False, call_id):
                            pass
                except ConfirmationExpiredError:
                    pass
                except Exception as exc:  # record and continue: one failure must not stop the run
                    print(f"  {item['id']}: {type(exc).__name__}: {exc}", flush=True)
                await memory.drain()
                for i, (trace, body) in enumerate(pending):
                    records.append(
                        Record(
                            id=item["id"],
                            set=item["set"],
                            expected=item["expected"],
                            kind="message" if i == 0 else "confirm",
                            handled_by=body.get("handled_by") or "none",
                            outcome=body["outcome"],
                            seconds=round(body["seconds"], 3),
                            first_event_seconds=round(body["first_event_seconds"], 3)
                            if body.get("first_event_seconds")
                            else None,
                            trace=trace,
                        )
                    )
                pending.clear()
                last = records[-1] if records else None
                if last and last.id == item["id"]:
                    cost = last.trace.cost_usd if last.trace else None
                    print(
                        f"  [{n}/{len(items)}] {item['id']:<14} {last.handled_by:<10} "
                        f"{last.outcome:<22} {last.seconds:5.2f} s  "
                        f"${cost or 0:.4f}",
                        flush=True,
                    )
            if current_set is not None:
                pass_stats[current_set] = cache_counts(deps)
            caches = {"cumulative_after_set": pass_stats}
        await engine.dispose()
    return records, caches


def cache_counts(deps: GraphDeps) -> dict[str, tuple[int, int]]:
    from support_agent.api.main import cache_stats

    return cache_stats(deps)


# ------------------------------------------------------------------------------ report


def summarise(records: list[Record], caches: dict[str, Any]) -> dict[str, Any]:
    messages = [r for r in records if r.kind == "message"]
    by_route: dict[str, list[Record]] = defaultdict(list)
    for r in messages:
        by_route[r.handled_by].append(r)

    def cost_of(rs: list[Record]) -> list[float]:
        return [r.trace.cost_usd for r in rs if r.trace and r.trace.cost_usd is not None]

    def reply_cost(r: Record) -> float | None:
        """Cost without the background memory consolidation."""
        if r.trace is None:
            return None
        calls = [c for c in r.trace.llm_calls if c.node != "memory_consolidation"]
        costs = [c.cost_usd for c in calls]
        return None if any(c is None for c in costs) else sum(c or 0.0 for c in costs)

    routes: dict[str, Any] = {}
    for route, rs in sorted(by_route.items()):
        first_pass = [r for r in rs if r.set != "answers_repeat"]
        routes[route] = {
            "latency_s": stats([r.seconds for r in first_pass]),
            "first_event_s": stats(
                [r.first_event_seconds for r in first_pass if r.first_event_seconds]
            ),
            "llm_calls_mean": round(
                statistics.fmean([len(r.trace.llm_calls) for r in first_pass if r.trace] or [0]), 2
            ),
            "cost_per_ticket_usd": cost_stats(cost_of(first_pass)),
            "cost_reply_usd": cost_stats(
                [rc for r in first_pass if (rc := reply_cost(r)) is not None]
            ),
            # same messages as n and the latencies (the repeat pass is reported separately)
            "outcomes": dict(sorted(_count(r.outcome for r in first_pass).items())),
        }
    repeat = [r for r in messages if r.set == "answers_repeat"]
    first = [r for r in messages if r.set == "answers_first"]
    confirms = [r for r in records if r.kind == "confirm"]

    nodes: dict[str, list[float]] = defaultdict(list)
    models: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "seconds": [],
            "input": 0,
            "cache_read": 0,
            "cache_write": 0,
            "output": 0,
            "cost": 0.0,
        }
    )
    fan_sum, fan_wall = [], []
    for r in records:
        if r.trace is None or r.set == "answers_repeat":
            continue
        for node, sec in r.trace.node_seconds().items():
            nodes[node].append(sec)
        for c in r.trace.llm_calls:
            mdl = models[c.model]
            mdl["seconds"].append(c.seconds)
            mdl["input"] += c.usage.input
            mdl["cache_read"] += c.usage.cache_read
            mdl["cache_write"] += c.usage.cache_write
            mdl["output"] += c.usage.output
            mdl["cost"] += c.cost_usd or 0.0
        if (saving := r.trace.parallel_saving(FAN_OUT)) is not None:
            fan_sum.append(saving[0])
            fan_wall.append(saving[1])
    model_rows = {
        name: {
            "calls": len(m["seconds"]),
            "latency_s": stats(m["seconds"]),
            "input_tokens": m["input"],
            "cache_read_share": round(m["cache_read"] / m["input"], 3) if m["input"] else 0.0,
            "cache_write_tokens": m["cache_write"],
            "output_tokens": m["output"],
            "cost_usd": round(m["cost"], 4),
        }
        for name, m in sorted(models.items())
    }
    total_cost = sum(cost_of([r for r in records]))
    knowledge = [r.seconds for r in by_route.get("knowledge", []) if r.set != "answers_repeat"]
    return {
        "turns": len(records),
        "messages": len(messages),
        "confirmations": len(confirms),
        "routes": routes,
        "nodes": {k: stats(v) for k, v in sorted(nodes.items())},
        "models": model_rows,
        "fan_out": {
            "nodes": FAN_OUT,
            "sum_s": stats(fan_sum),
            "wall_s": stats(fan_wall),
        },
        "repeat_pass": {
            "first_latency_s": stats([r.seconds for r in first]),
            "repeat_latency_s": stats([r.seconds for r in repeat]),
            "first_cost_usd": cost_stats(cost_of(first)),
            "repeat_cost_usd": cost_stats(cost_of(repeat)),
            "repeat_handled_by": _count(r.handled_by for r in repeat),
        },
        "confirm_latency_s": stats([r.seconds for r in confirms]),
        "caches": caches,
        "total_cost_usd": round(total_cost, 4),
        "n5": {
            "knowledge_p50_s": round(percentile(knowledge, 50), 3) if knowledge else None,
            "knowledge_p95_s": round(percentile(knowledge, 95), 3) if knowledge else None,
        },
    }


def _count(values: Any) -> dict[str, int]:
    out: dict[str, int] = defaultdict(int)
    for v in values:
        out[v] += 1
    return dict(out)


def _fmt(s: dict[str, float], unit: str = "s", digits: int = 2) -> str:
    if not s.get("n"):
        return "–"
    return f"{s['p50']:.{digits}f} / {s['p95']:.{digits}f} {unit}"


def render(res: dict[str, Any]) -> str:
    s = res["summary"]
    lines = [
        f"# Latency and cost {res['date']}"
        + ("" if res["prompt_cache"] else " (prompt cache off)"),
        "",
        f"Configuration: {json.dumps(res['config'])}. Prompt cache: "
        f"{'on' if res['prompt_cache'] else 'off'}. Prices: {res['prices']}",
        "",
        f"{s['messages']} messages (each a new ticket) + {s['confirmations']} declined "
        f"confirmations, sequential, real models, on a database copy. Wall time "
        f"{res['seconds']} s. Total model cost at list prices: ${s['total_cost_usd']:.4f}.",
        "",
        "## Per route (first pass)",
        "",
        "| Route | n | latency p50 / p95 | first progress event p50 / p95 | model calls / msg | "
        "cost per ticket mean (p50 / p95) | of which reply | outcomes |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for route, r in s["routes"].items():
        c, rc = r["cost_per_ticket_usd"], r["cost_reply_usd"]
        cost = f"${c['mean']:.4f} (${c['p50']:.4f} / ${c['p95']:.4f})" if c.get("n") else "n/a"
        reply = f"${rc['mean']:.4f}" if rc.get("n") else "n/a"
        lines.append(
            f"| {route} | {r['latency_s']['n']} | {_fmt(r['latency_s'])} | "
            f"{_fmt(r['first_event_s'])} | {r['llm_calls_mean']} | {cost} | {reply} | "
            f"{r['outcomes']} |"
        )
    n5 = s["n5"]
    lines += [
        "",
        f"N5 (knowledge answers p50 ≤ 3 s, p95 ≤ 6 s): p50 {n5['knowledge_p50_s']} s, "
        f"p95 {n5['knowledge_p95_s']} s.",
        "",
        "Cost per ticket includes the background memory consolidation after the reply "
        "('of which reply' excludes it). Declined confirmations: "
        f"{_fmt(s['confirm_latency_s'])}.",
        "",
        "## Per node (all routes, first pass)",
        "",
        "| Node | n | p50 / p95 |",
        "|---|---|---|",
    ]
    for node, v in s["nodes"].items():
        lines.append(f"| {node} | {v['n']} | {_fmt(v, 's', 3)} |")
    fan = s["fan_out"]
    lines += [
        "",
        f"Parallel fan-out ({', '.join(fan['nodes'])}): sum of node times "
        f"{_fmt(fan['sum_s'])}, wall time {_fmt(fan['wall_s'])} (p50 / p95).",
        "",
        "## Per model",
        "",
        "| Model | calls | latency p50 / p95 | input tokens | read from prompt cache | "
        "cache writes | output tokens | cost |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, m in s["models"].items():
        lines.append(
            f"| {name} | {m['calls']} | {_fmt(m['latency_s'])} | {m['input_tokens']:,} | "
            f"{m['cache_read_share']:.1%} | {m['cache_write_tokens']:,} | {m['output_tokens']:,} | "
            f"${m['cost_usd']:.4f} |"
        )
    rp = s["repeat_pass"]
    lines += [
        "",
        "## Repeat pass (same questions, new tickets)",
        "",
        "| Pass | latency p50 / p95 | cost per ticket p50 / p95 |",
        "|---|---|---|",
        f"| first | {_fmt(rp['first_latency_s'])} | {_fmt(rp['first_cost_usd'], 'USD', 4)} |",
        f"| repeat | {_fmt(rp['repeat_latency_s'])} | {_fmt(rp['repeat_cost_usd'], 'USD', 4)} |",
        "",
        f"Repeat pass handled by: {rp['repeat_handled_by']}.",
        "",
        "## Caches (cumulative hits / misses after each set)",
        "",
        "| After set | " + " | ".join(_cache_names(s)) + " |",
        "|---" * (len(_cache_names(s)) + 1) + "|",
    ]
    for set_name, counts in s["caches"].get("cumulative_after_set", {}).items():
        cells = []
        for name in _cache_names(s):
            h, m = counts.get(name, (0, 0))
            cells.append(f"{h} / {m} ({h / (h + m):.0%})" if h + m else "–")
        lines.append(f"| {set_name} | " + " | ".join(cells) + " |")
    if res.get("baseline"):
        lines += ["", render_comparison(res, res["baseline"])]
    return "\n".join(lines) + "\n"


def _cache_names(s: dict[str, Any]) -> list[str]:
    names: set[str] = set()
    for counts in s["caches"].get("cumulative_after_set", {}).values():
        names |= set(counts)
    return sorted(names)


def render_comparison(res: dict[str, Any], base: dict[str, Any]) -> str:
    lines = [
        "## Prompt caching: on vs off",
        "",
        f"Baseline: `{base['file']}` (same workload, prompt cache off).",
        "",
        "| Route | latency p50 off → on | cost per ticket mean off → on |",
        "|---|---|---|",
    ]
    for route, r in res["summary"]["routes"].items():
        b = base["summary"]["routes"].get(route)
        if not b or not b["latency_s"].get("n"):
            continue
        c_on, c_off = r["cost_per_ticket_usd"], b["cost_per_ticket_usd"]
        cost = (
            f"${c_off['mean']:.4f} → ${c_on['mean']:.4f} ({c_on['mean'] / c_off['mean'] - 1:+.0%})"
            if c_on.get("n") and c_off.get("n") and c_off["mean"]
            else "n/a"
        )
        lines.append(
            f"| {route} | {b['latency_s']['p50']:.2f} → {r['latency_s']['p50']:.2f} s | {cost} |"
        )
    return "\n".join(lines)


def rerender(name: str) -> None:
    """Re-score a recorded run (fan-out wall times and cache counts come from its old summary)."""
    runs = REPORTS / "runs" / f"performance_{name}.jsonl"
    old_path = REPORTS / f"performance_{name}.json"
    old = json.loads(old_path.read_text("utf-8"))
    records = [Record.from_json(json.loads(line)) for line in runs.read_text("utf-8").splitlines()]
    summary = summarise(records, old["summary"]["caches"])
    summary["fan_out"] = old["summary"]["fan_out"]
    res = old | {"summary": summary}
    if res["prompt_cache"] and "_" not in name:
        base_path = REPORTS / f"performance_{name}_nocache.json"
        if base_path.exists():
            res["baseline"] = json.loads(base_path.read_text("utf-8")) | {
                "file": base_path.relative_to(PROJECT_ROOT).as_posix()
            }
    old_path.write_text(json.dumps(old | {"summary": summary}, indent=2, default=str), "utf-8")
    old_path.with_suffix(".md").write_text(render(res), "utf-8")
    print(f"report: {old_path.with_suffix('.md').relative_to(PROJECT_ROOT).as_posix()}")


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--limit", type=int, help="first N items per set (smoke run)")
    parser.add_argument("--no-prompt-cache", action="store_true")
    parser.add_argument("--sets", help="e.g. 'answers_first' (default: all sets)")
    parser.add_argument("--tag", help="suffix of the report files, e.g. 'noprefetch'")
    parser.add_argument(
        "--rerender", metavar="NAME", help="rebuild a report from its runs file, e.g. 2026-11-30"
    )
    args = parser.parse_args()
    if args.rerender:
        rerender(args.rerender)
        return
    settings = get_settings()
    prompt_cache = not args.no_prompt_cache and settings.prompt_cache
    items = workload(args.limit)
    if args.sets:
        wanted = set(args.sets.split(","))
        items = [i for i in items if i["set"] in wanted]
    today = date.today().isoformat()
    suffix = "" if prompt_cache else "_nocache"
    if args.limit:
        suffix += "_smoke"
    if args.tag:
        suffix += f"_{args.tag}"
    print(
        f"{len(items)} messages, profile {settings.model_profile.value}, "
        f"prompt cache {prompt_cache}"
    )
    t0 = time.perf_counter()
    records, caches = await run(items, prompt_cache)
    flush_langfuse()
    res: dict[str, Any] = {
        "date": today,
        "prompt_cache": prompt_cache,
        "config": describe(settings),
        "prices": default_pricing().source,
        "seconds": round(time.perf_counter() - t0),
        "summary": summarise(records, caches),
    }
    if prompt_cache and not args.tag and not args.sets:
        base_path = REPORTS / f"performance_{today}_nocache.json"
        if base_path.exists():
            res["baseline"] = json.loads(base_path.read_text("utf-8")) | {
                "file": base_path.relative_to(PROJECT_ROOT).as_posix()
            }
    runs = REPORTS / "runs" / f"performance_{today}{suffix}.jsonl"
    runs.parent.mkdir(parents=True, exist_ok=True)
    runs.write_text(
        "\n".join(json.dumps(r.to_json(), ensure_ascii=False) for r in records) + "\n", "utf-8"
    )
    out = REPORTS / f"performance_{today}{suffix}"
    body = {k: v for k, v in res.items() if k != "baseline"}
    out.with_suffix(".json").write_text(json.dumps(body, indent=2, default=str), "utf-8")
    out.with_suffix(".md").write_text(render(res), "utf-8")
    print(f"report: {out.with_suffix('.md').relative_to(PROJECT_ROOT).as_posix()}")


if __name__ == "__main__":
    use_selector_loop_policy()
    asyncio.run(main())
