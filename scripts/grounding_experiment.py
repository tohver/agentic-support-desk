"""Does the groundedness check separate wrong from correct answers? (I-12)

    uv run python scripts/grounding_experiment.py

Re-checks the recorded answers of the latest answers run (no new answers are generated) with
several check variants and reports, per variant: how many judge-wrong answers get a share below 1,
how many judge-correct answers do (false alarms), and the ROC AUC of the share. Sources are
rebuilt by re-running the deterministic retrieval with the configuration of the recorded run
(every full-text lexeme, as before M9). Writes reports/grounding_<date>.md/.json.
"""

from __future__ import annotations

import asyncio
import json
import sys
from datetime import date
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from support_agent.compat import use_selector_loop_policy
from support_agent.config import PROJECT_ROOT, Tier, get_settings
from support_agent.db.session import get_sessionmaker
from support_agent.llm import chat_model, embedding_identity, embeddings, resilient
from support_agent.rag import grounding
from support_agent.rag.grounding import GroundingCheck, check_groundedness
from support_agent.rag.rerank import build_reranker_with_fallback
from support_agent.rag.retrieval import RetrievalConfig, Retriever

RUNS = PROJECT_ROOT / "reports" / "runs"
REPORTS = PROJECT_ROOT / "reports"

VARIANTS: dict[str, tuple[Tier, str]] = {
    "small, M6 prompt": (Tier.SMALL, grounding.LENIENT_SYSTEM),
    "small, strict prompt (production since M10)": (Tier.SMALL, grounding.SYSTEM),
    "large, strict prompt": (Tier.LARGE, grounding.SYSTEM),
}


def auc(scores: list[float], labels: list[int]) -> float | None:
    """Probability that a correct answer scores higher than a wrong one (ties count half)."""
    pos = [s for s, y in zip(scores, labels, strict=True) if y == 1]
    neg = [s for s, y in zip(scores, labels, strict=True) if y == 0]
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


async def main() -> None:
    settings = get_settings()
    run = sorted(p for p in RUNS.glob("answers_20*.jsonl") if ".partial" not in p.name)[-1]
    rows = [json.loads(line) for line in run.read_text("utf-8").splitlines() if line]
    records = [r for r in rows if r.get("judge") and r.get("cited")]
    print(f"{len(records)} judged answers from {run.name}")
    sf = get_sessionmaker()
    retriever = Retriever(
        sf,
        embeddings(settings),
        build_reranker_with_fallback(settings),
        settings.default_tenant,
        embedding_identity(settings),
        RetrievalConfig(sparse_max_df=None),
    )
    sources: dict[str, list[str]] = {}
    for r in records:
        result = await retriever.retrieve(r["query"], use_cache=False)
        cited = set(r["cited"])  # document slugs of the cited sources
        blocks = [b for b in result.context if b.document_slug in cited]
        sources[r["item"]["id"]] = [f"{b.title}\n{b.text}" for b in blocks]

    labels = [int(r["judge"]["correct"] and r["judge"]["faithful"]) for r in records]
    out: dict[str, Any] = {"run": run.name, "n": len(records), "wrong": labels.count(0)}
    variants: dict[str, Any] = {}
    sem = asyncio.Semaphore(6)
    for name, (tier, system) in VARIANTS.items():
        model = resilient(
            chat_model(tier, settings=settings).with_structured_output(GroundingCheck)
        )

        async def one(r: dict[str, Any], model: Any = model, system: str = system) -> float:
            async with sem:
                res = await check_groundedness(
                    model, r["answer"]["answer"], sources[r["item"]["id"]], system=system
                )
                return res.share

        shares = await asyncio.gather(*(one(r) for r in records))
        flagged_wrong = sum(1 for s, y in zip(shares, labels, strict=True) if y == 0 and s < 1)
        flagged_ok = sum(1 for s, y in zip(shares, labels, strict=True) if y == 1 and s < 1)
        variants[name] = {
            "auc": auc(list(shares), labels),
            "wrong_flagged": flagged_wrong,
            "correct_flagged": flagged_ok,
            "shares_of_wrong": {
                r["item"]["id"]: round(s, 2)
                for r, s, y in zip(records, shares, labels, strict=True)
                if y == 0
            },
        }
        print(name, variants[name])
    out["variants"] = variants
    today = date.today().isoformat()
    (REPORTS / f"grounding_{today}.json").write_text(json.dumps(out, indent=2), "utf-8")
    lines = [
        f"# Groundedness check variants {today}",
        "",
        f"{out['n']} judged answers of `{run.name}` ({out['wrong']} judged wrong). "
        "A sentence share "
        "below 1 counts as 'flagged'. AUC: probability that a correct answer gets a higher share "
        "than a wrong one (0.5 = no signal).",
        "",
        "| Variant | wrong flagged | correct flagged (false alarms) | AUC |",
        "|---|---|---|---|",
    ]
    for name, v in variants.items():
        a = f"{v['auc']:.2f}" if v["auc"] is not None else "n/a"
        lines.append(
            f"| {name} | {v['wrong_flagged']} / {out['wrong']} | "
            f"{v['correct_flagged']} / {out['n'] - out['wrong']} | {a} |"
        )
    (REPORTS / f"grounding_{today}.md").write_text("\n".join(lines) + "\n", "utf-8")
    print(f"report: reports/grounding_{today}.md")


if __name__ == "__main__":
    use_selector_loop_policy()
    asyncio.run(main())
