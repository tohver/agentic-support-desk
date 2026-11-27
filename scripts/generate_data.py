"""Generate the synthetic PulseFit data set (seeded) into data/seed/*.jsonl.

Structured data (customers, plans, bookings, payments, ...) is deterministic from the seed.
Knowledge-base articles and historical ticket texts are written by the LLM from fixed facts and
scenarios, validated, and cached: re-running only regenerates entries whose inputs changed.

All timestamps are relative to ANCHOR; `seed_db.py` shifts them so that ANCHOR = load time.

Usage:
    uv run python scripts/generate_data.py                 # everything (LLM for KB + tickets)
    uv run python scripts/generate_data.py --only structured
    uv run python scripts/generate_data.py --only kb --force
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import random
import re
import sys
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # allow `python scripts/x.py`

from scripts.domain import pulsefit as pf
from scripts.domain.kb_outline import OUTLINE, ArticleSpec
from support_agent.compat import run
from support_agent.config import Tier

SEED = 42
ANCHOR = datetime(2026, 1, 5, 9, 0, tzinfo=UTC)  # a Monday, 09:00 UTC
OUT = Path(__file__).resolve().parents[1] / "data" / "seed"


def iso(dt: datetime) -> str:
    return dt.isoformat()


def write_jsonl(name: str, rows: list[dict[str, Any]]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.jsonl"
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"  wrote {len(rows):4d} rows -> {path.relative_to(OUT.parents[1])}")


def read_jsonl(name: str) -> list[dict[str, Any]]:
    path = OUT / f"{name}.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


# ------------------------------------------------------------------------- structured data

# Hand-made customers with well-defined situations, used by demos, tests and evaluation.
SCENARIO_CUSTOMERS: list[dict[str, Any]] = [
    {
        "name": "Anna Albers",
        "plan": "premium",
        "status": "active",
        "note": "happy premium member, upcoming bookings incl. reformer",
    },
    {
        "name": "Ben Brenner",
        "plan": "basic",
        "status": "active",
        "note": "basic member who used 7 of 8 classes",
    },
    {
        "name": "Clara Castell",
        "plan": "plus",
        "status": "blocked",
        "reason": "unpaid membership fee older than 10 days",
        "note": "blocked for failed payment",
    },
    {
        "name": "David Dorn",
        "plan": "plus",
        "status": "blocked",
        "reason": "house rules breach: shared QR code",
        "note": "blocked for misuse",
    },
    {"name": "Elif Engel", "plan": "plus", "status": "paused", "note": "frozen membership"},
    {
        "name": "Finn Falk",
        "plan": "premium",
        "status": "active",
        "note": "charged twice this month",
    },
    {
        "name": "Greta Gruber",
        "plan": "basic",
        "status": "active",
        "note": "new member within cooling-off, no visits",
    },
    {"name": "Hamid Hollis", "plan": "plus", "status": "cancelled", "note": "cancelled membership"},
    {
        "name": "Ines Ivers",
        "plan": "premium",
        "status": "active",
        "note": "past_due subscription, payment failed 3 days ago",
    },
    {
        "name": "Jan Jansen",
        "plan": "plus",
        "status": "active",
        "note": "has personal training booked and a late-cancel fee",
    },
]


def build_structured(rng: random.Random) -> dict[str, list[dict[str, Any]]]:
    tenants = [
        {
            "id": pf.TENANT_ID,
            "name": pf.TENANT_NAME,
            "policy": pf.POLICY,
            "escalation_sla": pf.ESCALATION_SLA,
        }
    ]
    plans = [{**p, "tenant_id": pf.TENANT_ID, "currency": pf.CURRENCY} for p in pf.PLANS]
    clubs = [{**c, "tenant_id": pf.TENANT_ID} for c in pf.CLUBS]
    own_clubs = [c for c in pf.CLUBS if not c["is_partner"]]
    plan_by_code = {p["code"]: p for p in pf.PLANS}

    # --- customers & subscriptions -----------------------------------------------------
    customers: list[dict[str, Any]] = []
    subscriptions: list[dict[str, Any]] = []
    used_names: set[str] = {c["name"] for c in SCENARIO_CUSTOMERS}
    specs: list[dict[str, Any]] = list(SCENARIO_CUSTOMERS)
    status_pool = ["active"] * 30 + ["paused"] * 4 + ["blocked"] * 2 + ["cancelled"] * 4
    while len(specs) < 50:
        name = f"{rng.choice(pf.FIRST_NAMES)} {rng.choice(pf.LAST_NAMES)}"
        if name in used_names:
            continue
        used_names.add(name)
        status = status_pool[len(specs) - len(SCENARIO_CUSTOMERS)]
        specs.append(
            {
                "name": name,
                "plan": rng.choices(["basic", "plus", "premium"], weights=[4, 4, 2])[0],
                "status": status,
                "reason": "unpaid membership fee older than 10 days"
                if status == "blocked"
                else None,
            }
        )

    for i, spec in enumerate(specs, start=1):
        cid = f"cus_{i:04d}"
        first, last = spec["name"].split(" ", 1)
        joined_days_ago = 5 if spec["name"] == "Greta Gruber" else rng.randint(40, 900)
        customers.append(
            {
                "id": cid,
                "tenant_id": pf.TENANT_ID,
                "full_name": spec["name"],
                "email": f"{first.lower()}.{last.lower()}@example.com",
                "phone": f"+49 555 {rng.randint(1000000, 9999999)}",
                "home_club_id": rng.choice(own_clubs)["id"],
                "status": spec["status"],
                "status_reason": spec.get("reason"),
                "language": "de" if rng.random() < 0.15 else "en",
                "marketing_opt_in": rng.random() < 0.4,
                "created_at": iso(ANCHOR - timedelta(days=joined_days_ago)),
            }
        )
        plan = plan_by_code[spec["plan"]]
        period_start = ANCHOR - timedelta(days=rng.randint(1, 25))
        if spec["name"] == "Greta Gruber":
            period_start = ANCHOR - timedelta(days=5)
        sub_status = {
            "active": "active",
            "paused": "frozen",
            "blocked": "past_due",
            "cancelled": "cancelled",
        }[spec["status"]]
        if spec["name"] == "Ines Ivers":
            sub_status = "past_due"
        if spec["status"] == "blocked" and "unpaid" not in (spec.get("reason") or ""):
            sub_status = "active"  # blocked for misuse, payments are fine
        quota = plan["monthly_class_quota"]
        used = (
            7
            if spec["name"] == "Ben Brenner"
            else (rng.randint(0, quota - 1) if quota else rng.randint(0, 20))
        )
        if spec["name"] == "Greta Gruber":
            used = 0
        subscriptions.append(
            {
                "id": f"sub_{i:04d}",
                "customer_id": cid,
                "plan_id": plan["id"],
                "status": sub_status,
                "started_at": iso(ANCHOR - timedelta(days=joined_days_ago)),
                "current_period_start": iso(period_start),
                "current_period_end": iso(period_start + timedelta(days=30)),
                "classes_used_this_period": used,
                "freeze_days_used_this_year": 21
                if sub_status == "frozen"
                else rng.choice([0, 0, 0, 7, 14]),
                "frozen_until": iso(ANCHOR + timedelta(days=rng.randint(5, 20)))
                if sub_status == "frozen"
                else None,
                "auto_renew": sub_status != "cancelled",
                "cancel_at_period_end": False,
                "created_at": iso(ANCHOR - timedelta(days=joined_days_ago)),
            }
        )

    # --- bookable items: own clubs, 7 days back to 14 days ahead -------------------------
    items: list[dict[str, Any]] = []
    class_types = [t for t in pf.CLASS_TYPES if t[0] == "class"]
    pt_type = next(t for t in pf.CLASS_TYPES if t[0] == "personal_training")
    sauna_type = next(t for t in pf.CLASS_TYPES if t[0] == "sauna")
    n = 0
    for club in own_clubs:
        for day in range(-7, 15):
            for hour in (7, 12, 18, 19):
                kind, title, dur, cap, tier, price = rng.choice(class_types)
                n += 1
                starts = (ANCHOR + timedelta(days=day)).replace(hour=hour)
                past = day < 0
                booked = cap if rng.random() < 0.12 else rng.randint(0, cap - 1)
                items.append(
                    {
                        "id": f"itm_{n:05d}",
                        "tenant_id": pf.TENANT_ID,
                        "club_id": club["id"],
                        "kind": kind,
                        "title": title,
                        "instructor": rng.choice(pf.INSTRUCTORS),
                        "starts_at": iso(starts),
                        "duration_min": dur,
                        "capacity": cap,
                        "booked_count": booked if not past else rng.randint(cap // 2, cap),
                        "min_plan_tier": tier,
                        "price": price,
                    }
                )
            if day % 2 == 0:
                for kind, title, dur, cap, tier, price in (pt_type, sauna_type):
                    n += 1
                    items.append(
                        {
                            "id": f"itm_{n:05d}",
                            "tenant_id": pf.TENANT_ID,
                            "club_id": club["id"],
                            "kind": kind,
                            "title": title,
                            "instructor": rng.choice(pf.INSTRUCTORS)
                            if kind == "personal_training"
                            else None,
                            "starts_at": iso((ANCHOR + timedelta(days=day)).replace(hour=16)),
                            "duration_min": dur,
                            "capacity": cap,
                            "booked_count": 0,
                            "min_plan_tier": tier,
                            "price": price,
                        }
                    )

    # --- bookings ----------------------------------------------------------------------
    bookings: list[dict[str, Any]] = []
    item_by_id = {it["id"]: it for it in items}
    b = 0

    def add_booking(cid: str, item: dict[str, Any], status: str) -> None:
        nonlocal b
        b += 1
        starts = datetime.fromisoformat(item["starts_at"])
        bookings.append(
            {
                "id": f"bkg_{b:05d}",
                "customer_id": cid,
                "item_id": item["id"],
                "status": status,
                "created_at": iso(min(starts - timedelta(days=2), ANCHOR - timedelta(hours=1))),
                "cancelled_at": iso(starts - timedelta(hours=3))
                if status == "late_cancelled"
                else None,
            }
        )
        if status == "booked":
            item["booked_count"] = min(item["capacity"], item["booked_count"] + 1)

    plan_tier = {p["id"]: p["tier"] for p in pf.PLANS}
    sub_by_customer = {s["customer_id"]: s for s in subscriptions}
    for cust in customers:
        tier = plan_tier[sub_by_customer[cust["id"]]["plan_id"]]
        eligible = [it for it in items if it["kind"] == "class" and it["min_plan_tier"] <= tier]
        future = [
            it
            for it in eligible
            if datetime.fromisoformat(it["starts_at"]) > ANCHOR + timedelta(hours=1)
        ]
        joined = datetime.fromisoformat(cust["created_at"])
        past = [
            it
            for it in eligible
            if joined < datetime.fromisoformat(it["starts_at"]) < ANCHOR  # only after joining
        ]
        if cust["full_name"] == "Greta Gruber":  # cooling-off scenario: no visits yet
            past = []
        for it in rng.sample(past, k=min(len(past), rng.randint(0, 4))):
            add_booking(
                cust["id"], it, rng.choices(["attended", "no_show", "late_cancelled"], [8, 1, 1])[0]
            )
        if cust["status"] == "active" and cust["full_name"] != "Greta Gruber":
            for it in rng.sample(
                [f for f in future if f["booked_count"] < f["capacity"]], k=rng.randint(0, 3)
            ):
                add_booking(cust["id"], it, "booked")

    # Scenario-specific bookings
    anna = "cus_0001"
    reformer = next(
        it
        for it in items
        if it["title"] == "Reformer Pilates"
        and datetime.fromisoformat(it["starts_at"]) > ANCHOR + timedelta(days=1)
    )
    add_booking(anna, reformer, "booked")
    soon = next(
        it
        for it in items
        if it["kind"] == "class"
        and it["min_plan_tier"] == 1
        and ANCHOR + timedelta(hours=3)
        <= datetime.fromisoformat(it["starts_at"])
        <= ANCHOR + timedelta(hours=10)
    )
    add_booking(anna, soon, "booked")  # inside the 12 h window -> late cancel fee if cancelled
    jan = "cus_0010"
    pt = next(
        it
        for it in items
        if it["kind"] == "personal_training"
        and datetime.fromisoformat(it["starts_at"]) > ANCHOR + timedelta(days=2)
    )
    add_booking(jan, pt, "booked")
    assert item_by_id  # items mutated in place (booked_count)

    # --- payments & refunds --------------------------------------------------------------
    payments: list[dict[str, Any]] = []
    refunds: list[dict[str, Any]] = []
    p = 0

    def add_payment(
        cid: str, kind: str, desc: str, amount: Decimal, status: str, when: datetime, method: str
    ) -> str:
        nonlocal p
        p += 1
        payments.append(
            {
                "id": f"pay_{p:05d}",
                "customer_id": cid,
                "kind": kind,
                "description": desc,
                "amount": str(amount),
                "refunded_amount": "0.00",
                "currency": "EUR",
                "status": status,
                "method": method,
                "created_at": iso(when),
            }
        )
        return f"pay_{p:05d}"

    for cust, sub in zip(customers, subscriptions, strict=True):
        plan = next(pl for pl in pf.PLANS if pl["id"] == sub["plan_id"])
        price = Decimal(plan["monthly_price"])
        method = rng.choice(["sepa", "sepa", "card", "paypal"])
        start = datetime.fromisoformat(sub["current_period_start"])
        months = 1 if cust["full_name"] == "Greta Gruber" else 3
        for m in range(months):
            when = start - timedelta(days=30 * m)
            status = "paid"
            if m == 0 and (sub["status"] == "past_due"):
                status = "failed"
            if sub["status"] == "frozen" and m == 0:
                price_m, desc = (
                    Decimal(str(pf.POLICY["freeze_fee_per_month"])),
                    "Membership freeze fee",
                )
            else:
                price_m, desc = price, f"{plan['name']} membership"
            add_payment(
                cust["id"], "membership", f"{desc} {when:%b %Y}", price_m, status, when, method
            )
        if cust["full_name"] == "Finn Falk":  # duplicate charge for the current month
            add_payment(
                cust["id"],
                "membership",
                f"{plan['name']} membership {start:%b %Y}",
                price,
                "paid",
                start + timedelta(minutes=2),
                method,
            )
        if cust["full_name"] == "Jan Jansen":
            add_payment(
                cust["id"],
                "fee",
                "Late cancellation fee: Spin Express",
                Decimal("5.00"),
                "paid",
                ANCHOR - timedelta(days=4),
                method,
            )
            pay = add_payment(
                cust["id"],
                "personal_training",
                "Personal training 5-pack",
                Decimal("220.00"),
                "paid",
                ANCHOR - timedelta(days=20),
                "card",
            )
            refunds.append(
                {
                    "id": "ref_0001",
                    "customer_id": cust["id"],
                    "payment_id": pay,
                    "amount": "44.00",
                    "reason": "Trainer left, one unused session",
                    "status": "pending",
                    "decided_reason": None,
                    "created_at": iso(ANCHOR - timedelta(days=1)),
                }
            )

    return {
        "tenants": tenants,
        "plans": plans,
        "clubs": clubs,
        "customers": customers,
        "subscriptions": subscriptions,
        "bookable_items": items,
        "bookings": bookings,
        "payments": payments,
        "refund_requests": refunds,
    }


# ------------------------------------------------------------------------- knowledge base

_NUM = re.compile(r"\d+(?:[.,]\d+)?")
KB_SYSTEM = (
    "You write help-centre articles for PulseFit, a fitness-club chain. Write in clear, friendly "
    "English for members. Use Markdown: one '# Title' line, a one-sentence intro, then 2-4 '## ' "
    "sections (use bullet lists where natural). State every given fact exactly, including all "
    "numbers, prices, durations and menu paths. Do not invent any other number, price, time limit, "
    "policy, URL or e-mail address. You may add generic practical guidance without numbers. "
    "Length: 150-350 words."
)


def spec_hash(spec: ArticleSpec) -> str:
    payload = json.dumps([spec.category, spec.title, spec.facts, spec.tags, KB_SYSTEM])
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def number_problems(spec: ArticleSpec, text: str) -> tuple[set[str], set[str]]:
    def norm(s: str) -> str:
        return s.replace(",", ".").rstrip("0").rstrip(".") if "." in s or "," in s else s

    expected = {norm(n) for f in spec.facts for n in _NUM.findall(f)}
    expected |= {norm(n) for n in _NUM.findall(spec.title)}
    found = {norm(n) for n in _NUM.findall(text)}
    allowed_extra = {"1", "2", "3", "4", "5"}  # list numbering / step counts
    return expected - found, found - expected - allowed_extra


async def write_article(model: Any, spec: ArticleSpec, sem: asyncio.Semaphore) -> dict[str, Any]:
    facts = "\n".join(f"- {f}" for f in spec.facts)
    prompt = f"Title: {spec.title}\nCategory: {spec.category}\nFacts:\n{facts}"
    feedback = ""
    async with sem:
        for attempt in range(3):
            msg = await model.ainvoke([("system", KB_SYSTEM), ("human", prompt + feedback)])
            text = str(msg.content).strip()
            missing, extra = number_problems(spec, text)
            if not missing and not extra:
                break
            feedback = (
                f"\n\nYour previous draft had problems. Missing numbers: {sorted(missing)}. "
                f"Numbers not in the facts (remove them): {sorted(extra)}. Rewrite the article."
            )
            print(
                f"    retry {attempt + 1} {spec.slug}: missing={sorted(missing)} extra={sorted(extra)}"
            )
        else:
            print(f"    WARNING {spec.slug}: still has number problems, kept for manual review")
    return {
        "slug": spec.slug,
        "tenant_id": pf.TENANT_ID,
        "category": spec.category,
        "title": spec.title,
        "tags": spec.tags,
        "language": "en",
        "audience": "customer",
        "facts": spec.facts,
        "content": text,
        "spec_hash": spec_hash(spec),
    }


async def build_kb(force: bool) -> list[dict[str, Any]]:
    from support_agent.llm import chat_model, resilient

    existing = {a["slug"]: a for a in read_jsonl("kb_articles")}
    model = resilient(chat_model(Tier.LARGE, temperature=None))
    sem = asyncio.Semaphore(8)
    tasks, kept = [], []
    for spec in OUTLINE:
        old = existing.get(spec.slug)
        if old and old["spec_hash"] == spec_hash(spec) and not force:
            kept.append(old)
        else:
            tasks.append(write_article(model, spec, sem))
    print(f"  kb: {len(kept)} cached, {len(tasks)} to write")
    written = await asyncio.gather(*tasks)
    by_slug = {a["slug"]: a for a in [*kept, *written]}
    return [by_slug[s.slug] for s in OUTLINE]


# ------------------------------------------------------------------------- historical tickets


class TicketText(BaseModel):
    subject: str = Field(description="short subject line, max 8 words")
    customer_message: str = Field(description="the customer's first message, 1-4 sentences")
    agent_reply: str = Field(description="the support reply that handled it, 1-4 sentences")
    summary: str = Field(description="one-sentence neutral summary of issue and outcome")


class PolicyCheck(BaseModel):
    consistent: bool = Field(description="true if the reply agrees with every policy fact")
    issues: list[str] = Field(description="each statement that contradicts or goes beyond facts")


# (category, situation, outcome, KB article slugs whose facts the reply must respect)
TICKET_SCENARIOS: list[tuple[str, str, str, list[str]]] = [
    ("login", "cannot log in, forgot password", "resolved", ["reset-password"]),
    (
        "login",
        "account locked after several wrong passwords",
        "resolved",
        ["account-locked-after-attempts"],
    ),
    (
        "bookings",
        "wants to cancel a yoga class that starts in two days",
        "resolved",
        ["cancel-a-booking"],
    ),
    (
        "bookings",
        "asks why a late cancellation fee was charged",
        "resolved",
        ["cancel-a-booking", "refund-late-cancel-fee"],
    ),
    ("bookings", "class full, asks about the waitlist", "resolved", ["waitlist"]),
    (
        "billing",
        "charged twice this month, angry",
        "resolved",
        ["duplicate-charge", "refund-timeline"],
    ),
    (
        "billing",
        "payment failed, account blocked, wants to pay",
        "resolved",
        ["failed-payment", "blocked-account-help"],
    ),
    (
        "refunds",
        "wants a refund of 3 months of fees because they did not go",
        "escalated",
        ["refund-policy"],
    ),
    (
        "refunds",
        "asks for refund of unused personal training sessions",
        "escalated",
        ["refund-personal-training", "refund-policy"],
    ),
    (
        "membership",
        "wants to freeze membership for a 3-week trip",
        "resolved",
        ["freeze-membership"],
    ),
    ("membership", "wants to cancel membership", "resolved", ["cancel-membership"]),
    (
        "membership",
        "account blocked for sharing QR code, disputes it",
        "escalated",
        ["blocked-account-help", "family-and-shared-accounts"],
    ),
    ("plans", "asks difference between Plus and Premium", "resolved", ["plans-overview"]),
    (
        "plans",
        "wants to upgrade to Premium for reformer pilates",
        "resolved",
        ["upgrade-plan", "class-types"],
    ),
    ("partners", "partner club refused check-in", "escalated", ["partner-checkin-problems"]),
    ("privacy", "requests a copy of their personal data", "resolved", ["data-export"]),
    ("app", "app crashes on Android when opening bookings", "resolved", ["app-crashes"]),
    ("clubs", "lost a jacket in the changing room", "resolved", ["lockers"]),
    ("clubs", "injured on a treadmill, wants compensation", "escalated", ["injury-in-club"]),
    ("promotions", "referral free month not applied", "resolved", ["refer-a-friend"]),
]

OUTCOME_RULES = {
    "resolved": "The reply solves the request itself, using only the facts below.",
    "escalated": (
        "The reply explains that the case is handed to the responsible specialist team and when "
        "they reply. It must NOT promise or announce any decision, refund, compensation or "
        "unblocking, and must not claim anything was already processed."
    ),
}

TICKET_PROMPT = """Write a realistic past customer-support exchange for PulseFit, a fitness-club chain.
Situation: {situation}
Outcome: {outcome}. {outcome_rule}

PulseFit policy facts (the only source of truth):
{facts}

Rules:
- The support reply must agree with every fact. Do not state any rule, price, fee, time frame,
  waiver or action that is not supported by the facts.
- Specialist response time frames: urgent {p1}, normal {p2}, low priority {p3}.
- No names, e-mail addresses or phone numbers.{feedback}"""

JUDGE_PROMPT = """You check a customer-support reply against company policy facts.
Mark it inconsistent if it contradicts a fact, invents a rule/fee/waiver/time frame not in the
facts, or (for outcome "escalated") promises or announces a decision, refund or compensation.
Outcome: {outcome}
Facts:
{facts}
Allowed response time frames: {sla}
Reply to check:
{reply}"""


def scenario_facts(slugs: list[str]) -> list[str]:
    by_slug = {s.slug: s for s in OUTLINE}
    return [f for slug in slugs for f in by_slug[slug].facts]


async def build_tickets(
    customers: list[dict[str, Any]], rng: random.Random, force: bool
) -> list[dict[str, Any]]:
    from support_agent.llm import chat_model, resilient

    existing = {t["id"]: t for t in read_jsonl("tickets")}
    writer = resilient(chat_model(Tier.LARGE, temperature=None).with_structured_output(TicketText))
    judge = resilient(chat_model(Tier.SMALL).with_structured_output(PolicyCheck))
    sem = asyncio.Semaphore(8)
    eligible = [c for c in customers if c["status"] != "cancelled"]
    sla = pf.ESCALATION_SLA

    # All random draws happen here, in order, so the plan is deterministic for the seed.
    plan: list[dict[str, Any]] = []
    for i in range(40):
        category, situation, outcome, slugs = TICKET_SCENARIOS[i % len(TICKET_SCENARIOS)]
        cust = rng.choice(eligible)
        created = ANCHOR - timedelta(days=rng.randint(3, 180), hours=rng.randint(0, 12))
        urgent = "angry" in situation or "injured" in situation
        plan.append(
            {
                "id": f"tkt_h{i + 1:03d}",
                "tenant_id": pf.TENANT_ID,
                "customer_id": cust["id"],
                "channel": rng.choice(["chat", "chat", "email", "app"]),
                "category": category,
                "situation": situation,
                "status": outcome,
                "kb_sources": slugs,
                "platform_urgency": "high" if urgent else "normal",
                "language": "en",
                "created_at": iso(created),
                "closed_at": iso(created + timedelta(hours=rng.randint(1, 30))),
            }
        )

    async def fill(t: dict[str, Any]) -> dict[str, Any]:
        facts = scenario_facts(t["kb_sources"])
        key = hashlib.sha256(
            json.dumps(
                [t["situation"], t["status"], t["customer_id"], facts, TICKET_PROMPT, JUDGE_PROMPT]
            ).encode()
        ).hexdigest()[:16]
        old = existing.get(t["id"])
        if old and old.get("spec_hash") == key and not force:
            return old
        fact_text = "\n".join(f"- {f}" for f in facts)
        feedback = ""
        consistent, issues = False, []
        async with sem:
            for attempt in range(3):
                text = await writer.ainvoke(
                    TICKET_PROMPT.format(
                        situation=t["situation"],
                        outcome=t["status"],
                        outcome_rule=OUTCOME_RULES[t["status"]],
                        facts=fact_text,
                        p1=sla["P1"],
                        p2=sla["P2"],
                        p3=sla["P3"],
                        feedback=feedback,
                    )
                )
                assert isinstance(text, TicketText)
                check = await judge.ainvoke(
                    JUDGE_PROMPT.format(
                        outcome=t["status"],
                        facts=fact_text,
                        sla=sla,
                        reply=text.agent_reply,
                    )
                )
                assert isinstance(check, PolicyCheck)
                consistent, issues = check.consistent, check.issues
                if consistent:
                    break
                print(f"    retry {attempt + 1} {t['id']}: {issues}")
                feedback = "\n\nA previous draft was rejected for: " + "; ".join(issues)
            else:
                print(f"    WARNING {t['id']}: still inconsistent, flagged for review")
        created = datetime.fromisoformat(t["created_at"])
        return {
            **t,
            "spec_hash": key,
            "subject": text.subject,
            "summary": text.summary,
            "policy_check": {"consistent": consistent, "issues": [] if consistent else issues},
            "messages": [
                {
                    "role": "customer",
                    "content": text.customer_message,
                    "channel_message_id": "m1",
                    "created_at": t["created_at"],
                },
                {
                    "role": "agent",
                    "content": text.agent_reply,
                    "channel_message_id": "m2",
                    "created_at": iso(created + timedelta(minutes=5)),
                },
            ],
            "metadata": {"category": t["category"], "outcome": t["status"]},
        }

    return list(await asyncio.gather(*(fill(t) for t in plan)))


# ------------------------------------------------------------------------- main


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["structured", "kb", "tickets"], action="append")
    parser.add_argument("--force", action="store_true", help="regenerate cached LLM output")
    args = parser.parse_args()
    only = set(args.only or ["structured", "kb", "tickets"])
    rng = random.Random(SEED)

    print(f"Generating PulseFit data (seed={SEED}, anchor={ANCHOR.isoformat()})")
    data = build_structured(rng)
    if "structured" in only:
        for name, rows in data.items():
            write_jsonl(name, rows)
    if "kb" in only:
        write_jsonl("kb_articles", await build_kb(args.force))
    if "tickets" in only:
        write_jsonl(
            "tickets", await build_tickets(data["customers"], random.Random(SEED + 1), args.force)
        )
    meta = {"seed": SEED, "anchor": ANCHOR.isoformat(), "kb_articles": len(OUTLINE)}
    (OUT / "_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(run(main()))
