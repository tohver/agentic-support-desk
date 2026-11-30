"""Build data/eval/retrieval.jsonl (LLM-assisted, then reviewed by a person).

Per article: two customer queries of rotating types. Plus multi-turn follow-ups and unanswerable
queries. Each query is labelled with its source article and, after an LLM judge reads the top-8
candidate articles, with every other article that also contains the answer (graded relevance:
source = 2, other = 1). Rejected candidates are kept as hard negatives.

Usage:
    uv run python scripts/build_eval_retrieval.py            # writes data/eval/retrieval.jsonl
    uv run python scripts/build_eval_retrieval.py --review   # also writes review/eval_retrieval.md
    uv run python scripts/build_eval_retrieval.py --grow-gap # appends vocabulary-gap and
                                                             # near-miss queries (I-17)

`--grow-gap` keeps the existing (reviewed) items and appends, per article, one query that
describes the need in everyday words without the article's terms ("bring a friend" for a guest
pass) and one near-miss question on the same topic that the article does not answer. Both are
labelled by the same judge; a near-miss the judge finds answered becomes `implicit`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.domain.kb_outline import OUTLINE
from support_agent.compat import run
from support_agent.config import PROJECT_ROOT, RerankerKind, Tier, get_settings
from support_agent.db.session import get_sessionmaker
from support_agent.llm import chat_model, embedding_identity, embeddings, resilient
from support_agent.rag.rerank import NoopReranker
from support_agent.rag.retrieval import RetrievalConfig, Retriever

OUT = PROJECT_ROOT / "data" / "eval" / "retrieval.jsonl"
SEED = 7
TYPES = ["paraphrase", "colloquial", "typo", "keyword"]
TYPE_HINTS = {
    "paraphrase": "a natural question in your own words; avoid reusing the article title's words",
    "colloquial": "informal, a bit emotional or chatty, as typed in a support chat",
    "typo": "a natural question with 1-2 realistic typos or missing apostrophes",
    "keyword": "a terse keyword-style search of 2-5 words, like typed into a search box",
}


class Query(BaseModel):
    query: str


class FollowUp(BaseModel):
    first_question: str = Field(description="customer's first question, answered by article A")
    assistant_answer: str = Field(description="short correct answer to the first question")
    follow_up: str = Field(
        description="customer's next message that only makes sense with the context and is "
        "answered by article B, e.g. 'and on the Premium plan?' or 'what if I'm late?'"
    )


class Judgement(BaseModel):
    relevant: list[str] = Field(description="slugs of articles that contain the answer")


UNANSWERABLE = [
    "Do you accept Pix or Apple Pay Later?",
    "Can I bring my dog to the gym?",
    "What protein shakes do you sell at the bar?",
    "Is there a PulseFit club in Vienna?",
    "Can I rent the studio for a private birthday party?",
    "Do you offer kids swimming lessons?",
    "What are the instructor salaries?",
    "Can I pay my membership with bitcoin?",
    "Do you have a club in Frankfurt airport?",
    "Can I bring my own personal trainer from outside?",  # answer: not allowed (house rules)
    "Do you sell gym equipment for home use?",
    "Are there tennis courts at your clubs?",
    "How do I become a PulseFit franchise owner?",
    "Can I get a membership for my company of 2000 employees with a custom app?",
    "Do you offer physiotherapy covered by public insurance?",
]
# queries above that the KB does answer (kept as answerable with their article)
ANSWERABLE_OVERRIDES = {"Can I bring my own personal trainer from outside?": ["house-rules"]}


async def gen_queries(model: Any, rng: random.Random) -> list[dict[str, Any]]:
    sem = asyncio.Semaphore(8)
    jobs = []
    for i, spec in enumerate(OUTLINE):
        types = [TYPES[(2 * i) % 4], TYPES[(2 * i + 1) % 4]]
        for qtype in types:
            jobs.append((spec, qtype))

    async def one(spec: Any, qtype: str) -> dict[str, Any]:
        facts = "\n".join(f"- {f}" for f in spec.facts)
        prompt = (
            "You are a PulseFit gym member writing to support. Write ONE message whose answer is "
            f"in this help article.\nArticle: {spec.title}\nFacts:\n{facts}\n\n"
            f"Style: {TYPE_HINTS[qtype]}. Ask about one specific fact; do not quote the article."
        )
        async with sem:
            q = await model.ainvoke(prompt)
        assert isinstance(q, Query)
        return {
            "query": q.query.strip(),
            "type": qtype,
            "source": spec.slug,
            "category": spec.category,
            "history": [],
        }

    return list(await asyncio.gather(*(one(s, t) for s, t in jobs)))


async def gen_followups(model: Any, rng: random.Random, n: int = 24) -> list[dict[str, Any]]:
    by_cat: dict[str, list[Any]] = {}
    for spec in OUTLINE:
        by_cat.setdefault(spec.category, []).append(spec)
    pairs = []
    cats = sorted(c for c, specs in by_cat.items() if len(specs) >= 2)
    while len(pairs) < n:
        cat = cats[len(pairs) % len(cats)]
        a, b = rng.sample(by_cat[cat], 2)
        if len(pairs) % 3 == 0:
            b = a  # follow-up about the same article (a different fact)
        pairs.append((a, b))

    async def one(a: Any, b: Any) -> dict[str, Any]:
        fa = "\n".join(f"- {f}" for f in a.facts)
        fb = "\n".join(f"- {f}" for f in b.facts)
        out = await model.ainvoke(
            "Write a short two-turn support chat for PulseFit (a gym chain).\n"
            f"Article A '{a.title}':\n{fa}\nArticle B '{b.title}':\n{fb}\n"
            "The first question is answered by A. The follow-up is answered by B (if A and B are "
            "the same, by another fact of A) and must rely on the context: use pronouns or "
            "ellipsis such as 'and what about...', 'what if...', 'how long does that take?'."
        )
        assert isinstance(out, FollowUp)
        return {
            "query": out.follow_up.strip(),
            "type": "followup",
            "source": b.slug,
            "category": b.category,
            "history": [["customer", out.first_question], ["assistant", out.assistant_answer]],
        }

    sem = asyncio.Semaphore(8)

    async def guarded(a: Any, b: Any) -> dict[str, Any]:
        async with sem:
            return await one(a, b)

    return list(await asyncio.gather(*(guarded(a, b) for a, b in pairs)))


async def label(
    items: list[dict[str, Any]], judge: Any, retriever: Retriever, rewrite: Any
) -> None:
    """Add relevant_docs (graded) and hard negatives using top-8 candidates + an LLM judge."""
    from support_agent.rag.query import standalone_question

    articles = {s.slug: s for s in OUTLINE}
    sem = asyncio.Semaphore(8)

    async def one(item: dict[str, Any]) -> None:
        async with sem:
            query = item["query"]
            if item["history"]:
                query = await standalone_question(
                    rewrite, [tuple(h) for h in item["history"]], query
                )
            item["standalone"] = query
            res = await retriever.retrieve(
                query, config=RetrievalConfig(use_rerank=False, final_k=12)
            )
            candidates = [s for s in res.ranked_slugs if s in articles][:8]
            for slug in (item.get("source"), item.get("near")):
                if slug and slug not in candidates:
                    candidates.append(slug)
            listing = "\n\n".join(
                f"[{slug}] {articles[slug].title}\n"
                + "\n".join(f"- {f}" for f in articles[slug].facts)
                for slug in candidates
            )
            verdict = await judge.ainvoke(
                "Which of these help-centre articles contain the information needed to answer the "
                "customer's question (fully or for the main part)? Return their slugs; return an "
                f"empty list if none does.\nQuestion: {query}\n\n{listing}"
            )
        assert isinstance(verdict, Judgement)
        picked = [s for s in verdict.relevant if s in candidates]
        rel: dict[str, int] = {s: 1 for s in picked}
        if item.get("source"):
            rel[item["source"]] = 2
        item["relevant_docs"] = rel
        item["hard_negatives"] = [s for s in candidates[:5] if s not in rel]
        if item["type"] in ("unanswerable", "near_miss") and rel:
            item["type"] = "implicit"  # answered by implication, e.g. list of payment methods
        item["judge_agreed_with_source"] = (
            item.get("source") in picked if item.get("source") else None
        )

    await asyncio.gather(*(one(i) for i in items))


GAP_PROMPT = """You are a PulseFit gym member writing to support. You do not know the words the
help centre uses. Write ONE message whose answer is in this help article.
Article: {title}
Facts:
{facts}

Describe your situation in everyday words. Do not use the article title's words or the
distinctive terms of the facts (product, plan, feature or policy names): say what you want to do,
the way a customer would (for example "bring a friend" instead of "guest pass", "pause my
membership" instead of "freeze"). Ask about one specific fact."""

NEAR_MISS_PROMPT = """You are a PulseFit gym member writing to support. Write ONE realistic
question on the same topic as this help article that the article does NOT answer (a detail,
situation or option it does not mention). Do not ask about anything listed in the facts.
Article: {title}
Facts:
{facts}"""


async def gen_gap(model: Any) -> list[dict[str, Any]]:
    """Per article: one vocabulary-gap query and one near-miss question."""
    sem = asyncio.Semaphore(8)

    async def one(spec: Any, kind: str) -> dict[str, Any]:
        facts = "\n".join(f"- {f}" for f in spec.facts)
        prompt = GAP_PROMPT if kind == "vocabulary_gap" else NEAR_MISS_PROMPT
        async with sem:
            q = await model.ainvoke(prompt.format(title=spec.title, facts=facts))
        assert isinstance(q, Query)
        gap = kind == "vocabulary_gap"
        return {
            "query": q.query.strip(),
            "type": kind,
            "source": spec.slug if gap else None,
            "near": None if gap else spec.slug,
            "category": spec.category,
            "history": [],
        }

    jobs = [(s, k) for s in OUTLINE for k in ("vocabulary_gap", "near_miss")]
    return list(await asyncio.gather(*(one(s, k) for s, k in jobs)))


def write_review(items: list[dict[str, Any]], path: Path) -> None:
    lines = [
        "# Retrieval eval set review",
        "",
        f"{len(items)} queries. Check: is the query realistic? Are the relevant articles "
        "right (★ = source, • = also relevant)? Flag the id of anything wrong.",
        "",
    ]
    for it in items:
        lines.append(f"### {it['id']} · {it['type']} · {it.get('category') or '-'}")
        for role, text in it["history"]:
            lines.append(f"> _{role}_: {text}")
        lines.append(f"**Query:** {it['query']}")
        if it.get("standalone") and it["standalone"] != it["query"]:
            lines.append(f"*(standalone: {it['standalone']})*")
        rel = it["relevant_docs"]
        marks = ", ".join(
            ("★ " if g == 2 else "• ") + s for s, g in sorted(rel.items(), key=lambda kv: -kv[1])
        )
        lines.append(f"**Relevant:** {marks or '(none – unanswerable)'}")
        if it.get("judge_agreed_with_source") is False:
            lines.append("⚠️ judge did not confirm the source article")
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def inject_typo(query: str, rng: random.Random) -> str:
    """One realistic typo (swapped or dropped inner letter) in a word of 5+ letters.

    The LLM often ignores the 'add typos' instruction; this guarantees the query type tests it.
    """
    words = query.split(" ")
    candidates = [i for i, w in enumerate(words) if len(w) >= 5 and w.isalpha()]
    if not candidates:
        return query
    i = rng.choice(candidates)
    w = words[i]
    j = rng.randrange(1, len(w) - 2)
    words[i] = w[:j] + w[j + 1] + w[j] + w[j + 2 :] if rng.random() < 0.5 else w[:j] + w[j + 1 :]
    return " ".join(words)


def write_items(items: list[dict[str, Any]]) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="\n") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False, sort_keys=True) + "\n")


async def grow_gap(writer: Any, judge: Any, retriever: Retriever, rewrite: Any) -> int:
    items = [json.loads(line) for line in OUT.read_text(encoding="utf-8").splitlines() if line]
    if any(it["type"] in ("vocabulary_gap", "near_miss") for it in items):
        print("vocabulary-gap queries already present; nothing to do")
        return 1
    print("generating vocabulary-gap and near-miss queries ...")
    new = await gen_gap(writer)
    print(f"labelling {len(new)} queries ...")
    await label(new, judge, retriever, rewrite)
    start = len(items)
    for i, it in enumerate(new, start + 1):
        it["id"] = f"r{i:03d}"
        it["reviewed"] = False
    write_items(items + new)
    kinds: dict[str, int] = {}
    for it in new:
        kinds[it["type"]] = kinds.get(it["type"], 0) + 1
    disagree = sum(1 for it in new if it.get("judge_agreed_with_source") is False)
    print(f"appended {len(new)} queries {kinds}; judge disagreed with source on {disagree}")
    return 0


async def main(review: bool, grow: bool) -> int:
    settings = get_settings()
    rng = random.Random(SEED)
    writer = resilient(chat_model(Tier.LARGE, temperature=None).with_structured_output(Query))
    fu_writer = resilient(chat_model(Tier.LARGE, temperature=None).with_structured_output(FollowUp))
    judge = resilient(chat_model(Tier.LARGE, temperature=None).with_structured_output(Judgement))
    from support_agent.rag.query import StandaloneQuestion

    rewrite = resilient(chat_model(Tier.SMALL).with_structured_output(StandaloneQuestion))
    settings_no_rerank = settings.model_copy(update={"reranker": RerankerKind.NONE})
    retriever = Retriever(
        get_sessionmaker(),
        embeddings(settings),
        NoopReranker(),
        "pulsefit",
        embedding_identity(settings_no_rerank),
    )
    if grow:
        return await grow_gap(writer, judge, retriever, rewrite)

    print("generating queries ...")
    items = await gen_queries(writer, rng)
    items += await gen_followups(fu_writer, rng)
    typo_rng = random.Random(SEED + 1)
    for it in items:
        if it["type"] == "typo":
            it["query"] = inject_typo(it["query"], typo_rng)
    items += [
        {
            "query": q,
            "type": "unanswerable" if q not in ANSWERABLE_OVERRIDES else "paraphrase",
            "source": (ANSWERABLE_OVERRIDES.get(q) or [None])[0],
            "category": None,
            "history": [],
        }
        for q in UNANSWERABLE
    ]
    print(f"labelling {len(items)} queries ...")
    await label(items, judge, retriever, rewrite)
    for i, it in enumerate(items, 1):
        it["id"] = f"r{i:03d}"
        it["reviewed"] = False
    write_items(items)
    disagree = sum(1 for it in items if it.get("judge_agreed_with_source") is False)
    multi = sum(1 for it in items if len(it["relevant_docs"]) > 1)
    print(
        f"wrote {len(items)} queries -> {OUT.relative_to(PROJECT_ROOT)}; "
        f"{multi} with >1 relevant article; judge disagreed with source on {disagree}"
    )
    if review:
        write_review(items, PROJECT_ROOT / "review" / "eval_retrieval.md")
        print("review file: review/eval_retrieval.md")
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--review", action="store_true")
    p.add_argument("--grow-gap", action="store_true", help="append vocabulary-gap queries (I-17)")
    args = p.parse_args()
    sys.exit(run(main(args.review, args.grow_gap)))
