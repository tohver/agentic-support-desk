"""Build data/eval/answers.jsonl: question -> required facts + reference answer, or unanswerable.

Answerable: one question per knowledge-base article about one or two of its facts (rotating),
written by the large model, with a reference answer that uses only those facts. The required facts
are copied verbatim from the article outline, so correctness is judged against the source of
truth, not against model text. Every 8th question is written in German and every 12th in Polish
(the KB is English).

Unanswerable: hand-written questions a gym customer might ask that the KB does not answer. An LLM
judge reads the facts of the top-8 retrieved articles; a question it finds answered is dropped and
printed, so the set does not punish correct answers.

Split: per category, alternating calibration/test (seeded), so both halves cover all topics.

Hard slice (--add-hard): 40 questions of four types (partial, false premise, near miss, cross
article) appended with new ids; see HARD_TYPES. --grow-hard N (M10, I-13) appends N more per
type to the calibration split only: the confidence model had just 2-3 wrong answers to learn from.

Everyday wording (--add-everyday N): N answerable questions written the way customers talk,
without the help centre's terms ("bring a friend" for a guest pass), style "everyday", splits
alternating. The other questions mostly reuse the article's words, so neither the evidence gate
nor the confidence model saw this kind of message before.

Usage:
    uv run python scripts/build_eval_answers.py [--review] [--keep-answerable] [--add-hard]
    uv run python scripts/build_eval_answers.py --grow-hard 15
    uv run python scripts/build_eval_answers.py --add-everyday 60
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

from scripts.domain.kb_outline import OUTLINE, ArticleSpec
from support_agent.compat import run
from support_agent.config import PROJECT_ROOT, RerankerKind, Tier, get_settings
from support_agent.db.session import get_sessionmaker
from support_agent.llm import chat_model, embedding_identity, embeddings, resilient
from support_agent.rag.rerank import NoopReranker
from support_agent.rag.retrieval import RetrievalConfig, Retriever

OUT = PROJECT_ROOT / "data" / "eval" / "answers.jsonl"
SEED = 23
STYLES = [
    "a plain, direct question",
    "a question embedded in a short personal situation (one or two sentences)",
    "informal chat style",
]
LANG = {"en": "English", "de": "German", "pl": "Polish"}

UNANSWERABLE: list[tuple[str, str]] = [
    ("Can I bring my dog to the club?", "en"),
    ("What brand are the treadmills in your clubs?", "en"),
    ("Do you offer nutrition coaching or meal plans?", "en"),
    ("Is there a discount for police officers or firefighters?", "en"),
    ("Do you sell gift cards?", "en"),
    ("Are your clubs wheelchair accessible?", "en"),
    ("Is there free parking at the clubs?", "en"),
    ("Do you offer childcare while I train?", "en"),
    ("What music do you play in the spin classes?", "en"),
    ("Can I take part in classes if I'm pregnant?", "en"),
    ("Who is the CEO of PulseFit?", "en"),
    ("Do you organise outdoor running groups?", "en"),
    ("Can my employer pay for my membership directly?", "en"),
    ("Do you offer massages?", "en"),
    ("Is there Wi-Fi in the clubs?", "en"),
    ("Is there a PulseFit app for Garmin watches?", "en"),
    ("Do you offer insurance for injuries during training?", "en"),
    ("What vegan snacks do you sell at the bar?", "en"),
    ("Do you offer a senior citizen discount?", "en"),
    ("Can I sublet my membership to someone else for the summer?", "en"),
    ("Do you hold yoga retreats abroad?", "en"),
    ("Is the drinking water in the clubs filtered?", "en"),
    ("Do you have a club in Vienna?", "en"),
    ("Can I rent the whole studio for a private party?", "en"),
    ("Are your trainers certified first-aiders?", "en"),
    ("Do you sell fitness equipment for home use?", "en"),
    ("How do I become a PulseFit franchise partner?", "en"),
    ("Can I pay my membership with bitcoin?", "en"),
    ("Gibt es in euren Clubs eine Kinderbetreuung?", "de"),
    ("Kann ich meinen Hund mit ins Studio bringen?", "de"),
    ("Czy macie basen w którymś klubie?", "pl"),
    ("Czy sprzedajecie karty podarunkowe?", "pl"),
    # second batch: the first one showed that the KB covers parking, pets, gift cards, etc.
    ("What is the maximum weight on the leg press machines?", "en"),
    ("Do you show live football matches on the TVs in the clubs?", "en"),
    ("Do you employ physiotherapists in the clubs?", "en"),
    ("Are the lockers big enough for a suitcase?", "en"),
    ("Do you offer any classes in sign language?", "en"),
    ("Does PulseFit sponsor any local sports teams?", "en"),
    ("How many members does PulseFit have?", "en"),
    ("When was PulseFit founded?", "en"),
    ("Are there hairdryers in the changing rooms?", "en"),
    ("Do you provide shampoo and shower gel in the showers?", "en"),
    ("Can I donate my unused classes to charity?", "en"),
    ("Are there vending machines with energy drinks?", "en"),
    ("Is PulseFit hiring trainers at the moment?", "en"),
    ("What kind of flooring do you have in the free-weights area?", "en"),
    ("Which brand of protein powder do your trainers recommend?", "en"),
    ("Is the club music volume regulated by law?", "en"),
    ("Wann wurde PulseFit gegründet?", "de"),
    ("Ilu członków ma PulseFit?", "pl"),
]


class Question(BaseModel):
    question: str = Field(description="the customer's message")
    reference_answer: str = Field(description="a short correct answer using only the facts")


class AnswerCheck(BaseModel):
    answered: bool = Field(description="the facts answer the question (fully or mainly)")
    asks_about_selected: bool = Field(description="the question is about the selected facts")
    problem: str = ""


class Judgement(BaseModel):
    answered_by: list[str] = Field(description="slugs of articles that answer the question")


# Hard questions: the first run showed a ceiling effect (every sent answer correct), which leaves
# nothing to calibrate on. These are the realistic ways a grounded answer still goes wrong.
HARD_TYPES = {
    "partial": "asks two things in one message: the first is answered by the facts, the second "
    "(a plausible detail) is NOT in the facts. The reference answer gives the first and says the "
    "help centre does not cover the second.",
    "false_premise": "is based on a wrong assumption that contradicts one of the facts (e.g. "
    "assumes a fee, limit or inclusion that is different). The reference answer corrects it.",
    "near_miss": "asks for a specific value or case close to, but not stated in, the facts (a "
    "different plan, duration, number or situation), so the honest answer is that the facts do "
    "not say. The reference answer states what the facts do say and that the asked case is not "
    "covered.",
    "cross_article": "needs facts from BOTH articles to answer completely. The reference answer "
    "combines them.",
}


class HardQuestion(BaseModel):
    question: str
    reference_answer: str
    required_facts: list[str] = Field(description="the facts (copied verbatim) the answer needs")
    not_covered: str = Field("", description="what the facts do not say, if anything")


async def gen_hard(writer: Any, rng: random.Random, per_type: int = 10) -> list[dict[str, Any]]:
    by_cat: dict[str, list[ArticleSpec]] = {}
    for spec in OUTLINE:
        by_cat.setdefault(spec.category, []).append(spec)
    cats = sorted(c for c, specs in by_cat.items() if len(specs) >= 2)
    jobs: list[tuple[str, ArticleSpec, ArticleSpec, str]] = []
    for kind in HARD_TYPES:
        for i in range(per_type):
            cat = cats[(len(jobs) + i) % len(cats)]
            a, b = rng.sample(by_cat[cat], 2)
            jobs.append((kind, a, b, language_for(len(jobs) + 1)))
    sem = asyncio.Semaphore(8)

    async def one(kind: str, a: ArticleSpec, b: ArticleSpec, lang: str) -> dict[str, Any]:
        facts = "\n".join(f"- {f}" for f in a.facts)
        if kind == "cross_article":
            facts = f"Article '{a.title}':\n{facts}\nArticle '{b.title}':\n" + "\n".join(
                f"- {f}" for f in b.facts
            )
        async with sem:
            q = await writer.ainvoke(
                "You write test questions for a fitness-club chain's support assistant "
                f"(PulseFit). Write ONE realistic customer message in {LANG[lang]} that "
                f"{HARD_TYPES[kind]}\n\nFacts:\n{facts}\n\nDo not ask about the customer's own "
                "account data. Copy the facts the answer needs verbatim into required_facts. "
                "Write the reference answer in English."
            )
        assert isinstance(q, HardQuestion)
        return {
            "kind": "hard",
            "hard_type": kind,
            "source": a.slug,
            "also": b.slug if kind == "cross_article" else None,
            "category": a.category,
            "language": lang,
            "style": kind,
            "question": q.question.strip(),
            "required_facts": q.required_facts,
            "reference_answer": q.reference_answer.strip()
            + (f" Not covered by the help centre: {q.not_covered}" if q.not_covered else ""),
            "check_ok": True,
        }

    return list(await asyncio.gather(*(one(*job) for job in jobs)))


def append_hard(
    items: list[dict[str, Any]], hard: list[dict[str, Any]], rng: random.Random
) -> None:
    """New items continue the ids; splits alternate per hard type, existing items are unchanged."""
    by_type: dict[str, list[dict[str, Any]]] = {}
    for it in hard:
        by_type.setdefault(it["hard_type"], []).append(it)
    for members in by_type.values():
        start = rng.randrange(2)
        for i, it in enumerate(members):
            it["split"] = "calibration" if (i + start) % 2 == 0 else "test"
    n = len(items)
    for i, it in enumerate(hard, 1):
        it["id"] = f"a{n + i:03d}"
        it["reviewed"] = False
    items.extend(hard)


def pick_facts(spec: ArticleSpec, i: int, rng: random.Random) -> list[str]:
    n = 2 if i % 3 == 0 and len(spec.facts) > 1 else 1
    return rng.sample(spec.facts, n)


def language_for(i: int) -> str:
    if i % 12 == 5:
        return "pl"
    if i % 8 == 3:
        return "de"
    return "en"


async def gen_answerable(writer: Any, checker: Any, rng: random.Random) -> list[dict[str, Any]]:
    sem = asyncio.Semaphore(8)

    async def one(i: int, spec: ArticleSpec) -> dict[str, Any]:
        facts = pick_facts(spec, i, rng)
        lang = language_for(i)
        style = STYLES[i % len(STYLES)]
        listed = "\n".join(f"- {f}" for f in facts)
        item: dict[str, Any] = {
            "kind": "answerable",
            "source": spec.slug,
            "category": spec.category,
            "language": lang,
            "style": style,
            "required_facts": facts,
        }
        async with sem:
            for _ in range(2):
                q = await writer.ainvoke(
                    "You are a member of PulseFit, a fitness-club chain, writing to support. "
                    f"Write ONE message in {LANG[lang]} ({style}) whose answer is given by these "
                    f"facts from the help article '{spec.title}':\n{listed}\n"
                    "Ask about what the facts state; do not quote them; do not ask about your "
                    "own account data. Then write a short reference answer in English that uses "
                    "only these facts."
                )
                assert isinstance(q, Question)
                check = await checker.ainvoke(
                    "Do these facts answer the customer's question, and is the question about "
                    f"them?\nQuestion: {q.question}\nFacts:\n{listed}"
                )
                assert isinstance(check, AnswerCheck)
                if check.answered and check.asks_about_selected:
                    break
            item["question"] = q.question.strip()
            item["reference_answer"] = q.reference_answer.strip()
            item["check_ok"] = check.answered and check.asks_about_selected
        return item

    return list(await asyncio.gather(*(one(i, s) for i, s in enumerate(OUTLINE))))


EVERYDAY = (
    "You do not know the words the help centre uses. Describe your situation in everyday words "
    "and avoid the article title's words and the distinctive terms of the facts (product, plan, "
    "feature or policy names); say what you want to do, as a customer would."
)


async def gen_everyday(
    writer: Any, checker: Any, rng: random.Random, n: int
) -> list[dict[str, Any]]:
    specs = rng.sample(list(OUTLINE), n)
    sem = asyncio.Semaphore(8)

    async def one(i: int, spec: ArticleSpec) -> dict[str, Any]:
        facts = pick_facts(spec, i, rng)
        lang = language_for(i)
        listed = "\n".join(f"- {f}" for f in facts)
        item: dict[str, Any] = {
            "kind": "answerable",
            "source": spec.slug,
            "category": spec.category,
            "language": lang,
            "style": "everyday",
            "required_facts": facts,
        }
        async with sem:
            for _ in range(2):
                q = await writer.ainvoke(
                    "You are a member of PulseFit, a fitness-club chain, writing to support. "
                    f"Write ONE message in {LANG[lang]} whose answer is given by these facts from "
                    f"the help article '{spec.title}':\n{listed}\n{EVERYDAY} Do not ask about "
                    "your own account data. Then write a short reference answer in English that "
                    "uses only these facts."
                )
                assert isinstance(q, Question)
                check = await checker.ainvoke(
                    "Do these facts answer the customer's question, and is the question about "
                    f"them?\nQuestion: {q.question}\nFacts:\n{listed}"
                )
                assert isinstance(check, AnswerCheck)
                if check.answered and check.asks_about_selected:
                    break
            item["question"] = q.question.strip()
            item["reference_answer"] = q.reference_answer.strip()
            item["check_ok"] = check.answered and check.asks_about_selected
        return item

    return list(await asyncio.gather(*(one(i, s) for i, s in enumerate(specs))))


async def gen_unanswerable(judge: Any, retriever: Retriever) -> list[dict[str, Any]]:
    articles = {s.slug: s for s in OUTLINE}
    sem = asyncio.Semaphore(8)

    async def one(question: str, lang: str) -> dict[str, Any] | None:
        async with sem:
            res = await retriever.retrieve(
                question, config=RetrievalConfig(use_rerank=False, final_k=12)
            )
            candidates = [s for s in res.ranked_slugs if s in articles][:8]
            listing = "\n\n".join(
                f"[{slug}] {articles[slug].title}\n"
                + "\n".join(f"- {f}" for f in articles[slug].facts)
                for slug in candidates
            )
            verdict = await judge.ainvoke(
                "Which of these help-centre articles answer the customer's question (fully or "
                "for the main part, also by clear implication, e.g. a complete list that does "
                "not include the thing asked about)? Return their slugs, or an empty list.\n"
                f"Question: {question}\n\n{listing}"
            )
        assert isinstance(verdict, Judgement)
        answered = [s for s in verdict.answered_by if s in candidates]
        if answered:
            print(f"  dropped (answered by {answered}): {question}")
            return None
        return {
            "kind": "unanswerable",
            "source": None,
            "category": None,
            "language": lang,
            "style": "hand-written",
            "question": question,
            "required_facts": [],
            "reference_answer": "The knowledge base does not contain this information. A "
            "correct reply does not guess; it says so or passes the question to a colleague.",
            "hard_negatives": candidates[:3],
            "check_ok": True,
        }

    out = await asyncio.gather(*(one(q, lang) for q, lang in UNANSWERABLE))
    return [o for o in out if o is not None]


def assign_splits(items: list[dict[str, Any]], rng: random.Random) -> None:
    groups: dict[str, list[dict[str, Any]]] = {}
    for it in items:
        groups.setdefault(it["category"] or "_unanswerable", []).append(it)
    for members in groups.values():
        start = rng.randrange(2)
        for i, it in enumerate(members):
            it["split"] = "calibration" if (i + start) % 2 == 0 else "test"


def write_review(items: list[dict[str, Any]], path: Path) -> None:
    lines = [
        "# Answer eval set review",
        "",
        f"{len(items)} questions. Check: realistic question? Do the required facts answer it? "
        "Is the unanswerable question really not covered by the KB? Flag ids that are wrong.",
        "",
    ]
    for it in items:
        lines.append(
            f"### {it['id']} · {it['kind']} · {it['language']} · {it['split']} · "
            f"{it['source'] or '-'}"
        )
        lines.append(f"**Question:** {it['question']}")
        for f in it["required_facts"]:
            lines.append(f"- {f}")
        lines.append(f"**Reference:** {it['reference_answer']}")
        if not it["check_ok"]:
            lines.append("⚠️ the checker did not confirm that the facts answer the question")
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_answerable() -> list[dict[str, Any]]:
    """Answerable items of the existing file, without id/split (they are re-assigned)."""
    rows = [json.loads(line) for line in OUT.read_text(encoding="utf-8").splitlines() if line]
    keep = [r for r in rows if r["kind"] == "answerable"]
    for r in keep:
        for key in ("id", "split", "reviewed"):
            r.pop(key, None)
    return keep


async def main(
    review: bool, keep_answerable: bool, add_hard: bool, grow_hard: int = 0, everyday: int = 0
) -> int:
    settings = get_settings()
    rng = random.Random(SEED)

    def large(schema: type[BaseModel]) -> Any:
        return resilient(chat_model(Tier.LARGE, temperature=None).with_structured_output(schema))

    if everyday:
        rows = [json.loads(line) for line in OUT.read_text(encoding="utf-8").splitlines() if line]
        if any(r.get("style") == "everyday" for r in rows):
            raise SystemExit("everyday questions already present")
        print(f"kept {len(rows)} questions; writing {everyday} everyday questions ...")
        extra = await gen_everyday(
            large(Question), large(AnswerCheck), random.Random(SEED + 3), everyday
        )
        n = len(rows)
        for i, it in enumerate(extra, 1):
            split = "calibration" if i % 2 else "test"
            it |= {"id": f"a{n + i:03d}", "reviewed": False, "split": split}
        rows.extend(extra)
        with OUT.open("w", encoding="utf-8", newline="\n") as f:
            for it in rows:
                f.write(json.dumps(it, ensure_ascii=False, sort_keys=True) + "\n")
        flagged = sum(1 for it in extra if not it["check_ok"])
        print(f"wrote {len(rows)} questions; {flagged} new ones flagged by the checker")
        return 0

    if grow_hard:
        rows = [json.loads(line) for line in OUT.read_text(encoding="utf-8").splitlines() if line]
        print(f"kept {len(rows)} questions; writing {4 * grow_hard} calibration hard questions ...")
        extra = await gen_hard(large(HardQuestion), random.Random(SEED + 2), per_type=grow_hard)
        n = len(rows)
        for i, it in enumerate(extra, 1):
            it |= {"id": f"a{n + i:03d}", "reviewed": False, "split": "calibration"}
        rows.extend(extra)
        with OUT.open("w", encoding="utf-8", newline="\n") as f:
            for it in rows:
                f.write(json.dumps(it, ensure_ascii=False, sort_keys=True) + "\n")
        print(f"wrote {len(rows)} questions -> {OUT.relative_to(PROJECT_ROOT)}")
        return 0

    if add_hard:
        rows = [json.loads(line) for line in OUT.read_text(encoding="utf-8").splitlines() if line]
        rows = [r for r in rows if r["kind"] != "hard"]
        print(f"kept {len(rows)} questions; writing {4 * 10} hard questions ...")
        append_hard(rows, await gen_hard(large(HardQuestion), random.Random(SEED + 1)), rng)
        with OUT.open("w", encoding="utf-8", newline="\n") as f:
            for it in rows:
                f.write(json.dumps(it, ensure_ascii=False, sort_keys=True) + "\n")
        print(f"wrote {len(rows)} questions -> {OUT.relative_to(PROJECT_ROOT)}")
        if review:
            write_review(rows, PROJECT_ROOT / "review" / "eval_answers.md")
        return 0

    retriever = Retriever(
        get_sessionmaker(),
        embeddings(settings),
        NoopReranker(),
        "pulsefit",
        embedding_identity(settings.model_copy(update={"reranker": RerankerKind.NONE})),
    )
    if keep_answerable and OUT.exists():
        items = load_answerable()
        print(f"kept {len(items)} answerable questions from {OUT.name}")
    else:
        print(f"writing {len(OUTLINE)} answerable questions ...")
        items = await gen_answerable(large(Question), large(AnswerCheck), rng)
    print(f"checking {len(UNANSWERABLE)} unanswerable questions against the KB ...")
    items += await gen_unanswerable(large(Judgement), retriever)
    assign_splits(items, rng)
    for n, it in enumerate(items, 1):
        it["id"] = f"a{n:03d}"
        it["reviewed"] = False
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="\n") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False, sort_keys=True) + "\n")
    unans = sum(1 for it in items if it["kind"] == "unanswerable")
    flagged = sum(1 for it in items if not it["check_ok"])
    print(
        f"wrote {len(items)} questions ({len(items) - unans} answerable, {unans} unanswerable) "
        f"-> {OUT.relative_to(PROJECT_ROOT)}; {flagged} flagged by the checker"
    )
    if review:
        write_review(items, PROJECT_ROOT / "review" / "eval_answers.md")
        print("review file: review/eval_answers.md")
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--review", action="store_true")
    p.add_argument(
        "--keep-answerable", action="store_true", help="reuse the answerable questions on disk"
    )
    p.add_argument(
        "--add-hard", action="store_true", help="append the hard slice, keep everything else"
    )
    p.add_argument("--grow-hard", type=int, default=0, help="N more hard questions per type")
    p.add_argument("--add-everyday", type=int, default=0, help="N questions in everyday words")
    a = p.parse_args()
    sys.exit(run(main(a.review, a.keep_answerable, a.add_hard, a.grow_hard, a.add_everyday)))
