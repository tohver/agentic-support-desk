"""PulseFit: the fictional fitness-club chain used as the demo tenant.

Single source of truth for business rules. The tenant `policy` is stored in the database and read by
the tool services at runtime; the knowledge-base outline (`kb_outline.py`) quotes the same numbers, so
articles and tool behaviour cannot drift apart.
"""

from __future__ import annotations

from typing import Any

TENANT_ID = "pulsefit"
TENANT_NAME = "PulseFit"
CURRENCY = "EUR"

POLICY: dict[str, Any] = {
    # what the company does, for the agents' prompts (multi-tenant: no brand in code)
    "business": "a chain of fitness clubs (memberships with monthly class quotas, class and personal-training bookings, membership freeze, payments and refunds, partner clubs, a mobile app with digital check-in)",
    "currency": CURRENCY,
    # class times in the seed data and in replies are local times of this zone
    "timezone": "Europe/Berlin",
    # bookings
    "class_cancel_window_hours": 12,
    "pt_cancel_window_hours": 24,
    "late_cancel_fee": 5.00,
    "no_show_fee": 5.00,
    "pt_late_cancel_fee_share": 1.0,  # personal training: full price if cancelled late
    "booking_horizon_days": 14,
    "max_active_bookings": 6,
    "waitlist_max": 5,
    # membership freeze
    "freeze_min_days": 7,
    "freeze_notice_days": 0,
    "freeze_fee_per_month": 4.00,
    # cancellation of the membership
    "cancel_notice_days": 30,  # takes effect at the end of the period at least 30 days away
    "cooling_off_days": 14,  # new members: full refund within 14 days if no visit
    # refunds
    "refund_auto_approve_max": 30.00,  # larger refunds need a human
    "refund_window_days": 60,
    "duplicate_charge_auto_refund": True,
    # account
    "failed_payment_grace_days": 10,
    "max_login_attempts": 5,
    "lockout_minutes": 30,
    "guest_pass_min_age": 18,
    "data_export_days": 30,
}

ESCALATION_SLA: dict[str, str] = {
    "P1": "within 2 hours",
    "P2": "within 8 business hours",
    "P3": "within 2 business days",
}

PLANS: list[dict[str, Any]] = [
    {
        "id": "plan_basic",
        "code": "basic",
        "name": "Basic",
        "tier": 1,
        "monthly_price": "24.90",
        "monthly_class_quota": 8,
        "guest_passes_per_month": 0,
        "freeze_days_per_year": 30,
        "partner_club_access": False,
    },
    {
        "id": "plan_plus",
        "code": "plus",
        "name": "Plus",
        "tier": 2,
        "monthly_price": "39.90",
        "monthly_class_quota": 16,
        "guest_passes_per_month": 1,
        "freeze_days_per_year": 60,
        "partner_club_access": False,
    },
    {
        "id": "plan_premium",
        "code": "premium",
        "name": "Premium",
        "tier": 3,
        "monthly_price": "59.90",
        "monthly_class_quota": None,
        "guest_passes_per_month": 4,
        "freeze_days_per_year": 90,
        "partner_club_access": True,
    },
]

CLUBS: list[dict[str, Any]] = [
    {
        "id": "club_ber_mitte",
        "name": "PulseFit Berlin Mitte",
        "city": "Berlin",
        "is_partner": False,
        "opening_hours": "Mon-Sun 06:00-23:00",
    },
    {
        "id": "club_ber_kreuz",
        "name": "PulseFit Berlin Kreuzberg",
        "city": "Berlin",
        "is_partner": False,
        "opening_hours": "Mon-Sun 06:00-23:00",
    },
    {
        "id": "club_ham_alt",
        "name": "PulseFit Hamburg Altona",
        "city": "Hamburg",
        "is_partner": False,
        "opening_hours": "Mon-Fri 06:00-23:00, Sat-Sun 08:00-21:00",
    },
    {
        "id": "club_muc_sch",
        "name": "PulseFit Munich Schwabing",
        "city": "Munich",
        "is_partner": False,
        "opening_hours": "Mon-Sun 06:00-22:00",
    },
    {
        "id": "club_col_ehr",
        "name": "PulseFit Cologne Ehrenfeld",
        "city": "Cologne",
        "is_partner": False,
        "opening_hours": "Mon-Sun 07:00-22:00",
    },
    {
        "id": "club_partner_aqua",
        "name": "AquaVita Spa (partner)",
        "city": "Berlin",
        "is_partner": True,
        "opening_hours": "Mon-Sun 09:00-21:00",
    },
    {
        "id": "club_partner_climb",
        "name": "BoulderHaus (partner)",
        "city": "Hamburg",
        "is_partner": True,
        "opening_hours": "Mon-Sun 10:00-23:00",
    },
    {
        "id": "club_partner_box",
        "name": "Iron Ring Boxing (partner)",
        "city": "Munich",
        "is_partner": True,
        "opening_hours": "Mon-Sat 08:00-22:00",
    },
]

# kind, title, duration, capacity, min tier, price (0 = included in plan)
CLASS_TYPES: list[tuple[str, str, int, int, int, str]] = [
    ("class", "Yoga Flow", 60, 20, 1, "0"),
    ("class", "HIIT 30", 30, 16, 1, "0"),
    ("class", "Spin Express", 45, 24, 1, "0"),
    ("class", "Pilates Mat", 50, 18, 1, "0"),
    ("class", "Boxfit", 45, 14, 2, "0"),
    ("class", "Mobility Lab", 40, 15, 1, "0"),
    ("class", "Aqua Power", 45, 12, 2, "0"),
    ("class", "Reformer Pilates", 50, 8, 3, "0"),
    ("personal_training", "Personal Training 1:1", 60, 1, 1, "49.00"),
    ("sauna", "Sauna Slot", 90, 10, 2, "0"),
]

INSTRUCTORS = [
    "Mara Lindqvist",
    "Jonas Petrov",
    "Aylin Demir",
    "Theo Brandt",
    "Noor Haddad",
    "Lena Okafor",
    "Felix Moreau",
    "Ida Kowal",
]

FIRST_NAMES = [
    "Anna",
    "Ben",
    "Clara",
    "David",
    "Elif",
    "Finn",
    "Greta",
    "Hamid",
    "Ines",
    "Jan",
    "Kira",
    "Leon",
    "Mila",
    "Nico",
    "Olga",
    "Paul",
    "Rosa",
    "Sami",
    "Tara",
    "Umut",
    "Vera",
    "Wim",
    "Yara",
    "Zoe",
    "Arjun",
    "Bea",
    "Cem",
    "Dana",
    "Emil",
    "Frida",
]
LAST_NAMES = [
    "Albers",
    "Brenner",
    "Castell",
    "Dorn",
    "Engel",
    "Falk",
    "Gruber",
    "Hollis",
    "Ivers",
    "Jansen",
    "Kuhn",
    "Lorenz",
    "Marek",
    "Nowak",
    "Ortega",
    "Pohl",
    "Quast",
    "Reiter",
    "Sauer",
    "Thal",
    "Uhlig",
    "Vogt",
    "Wendt",
    "Yilmaz",
    "Zander",
]
