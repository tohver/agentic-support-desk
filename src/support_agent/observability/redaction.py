"""PII masking for prompts, logs, traces and memories.

Masks e-mail addresses, phone numbers, IBANs and card-like numbers (Luhn-checked, so booking ids
and dates are kept). Deliberately conservative: names are not masked, because agents greet the
customer by name and the profile already holds it.
"""

from __future__ import annotations

import re

EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){2,7}(?:[ ]?[A-Z0-9]{1,3})?\b")
CARD = re.compile(r"\b(?:\d[ -]?){12,18}\d\b")
# international (+49 ...) or national (0176 ...) format; ISO dates start with a year, not "0"/"+"
PHONE = re.compile(r"(?<![\w])(?:\+\d|0\d|\(\d)[\d ()/.-]{6,}\d\b")

MASKED = re.compile(r"\[(?:EMAIL|PHONE|IBAN|CARD)\]")  # what `redact` leaves behind


def _luhn_ok(digits: str) -> bool:
    total, alt = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
        alt = not alt
    return total % 10 == 0


def _card(match: re.Match[str]) -> str:
    digits = re.sub(r"\D", "", match.group())
    return "[CARD]" if 13 <= len(digits) <= 19 and _luhn_ok(digits) else match.group()


def _phone(match: re.Match[str]) -> str:
    digits = re.sub(r"\D", "", match.group())
    return "[PHONE]" if 9 <= len(digits) <= 15 else match.group()


def redact(text: str) -> str:
    text = EMAIL.sub("[EMAIL]", text)
    text = IBAN.sub("[IBAN]", text)
    text = CARD.sub(_card, text)
    return PHONE.sub(_phone, text)
