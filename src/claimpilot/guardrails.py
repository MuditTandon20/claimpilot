"""Input & output guardrails.

INPUT  — PII/PHI redaction before any text reaches an LLM, a log line or a trace.
         (HIPAA in healthcare, PCI-DSS for card numbers, GDPR/DPDP in general.)
OUTPUT — the member-facing explanation must not promise money the engine didn't
         approve, and must cite only clauses that were actually retrieved
         (anti-hallucination 'grounding check').

Defense in depth: regexes are a *first* layer. Production systems add an NER model
(e.g. Microsoft Presidio) — but regexes are deterministic, fast and testable,
which is why they always remain the first layer.
"""

import re
from dataclasses import dataclass, field


def luhn_valid(number: str) -> bool:
    """Luhn checksum — distinguishes real card numbers from random 16-digit ids,
    cutting false-positive redactions (e.g. claim ids, NPI numbers)."""
    digits = [int(d) for d in number if d.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("PHONE", re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}(?!\d)")),
    ("DOB", re.compile(r"\b(?:DOB|date of birth)[:\s]+\d{1,4}[/-]\d{1,2}[/-]\d{1,4}\b", re.IGNORECASE)),
]
_CARD = re.compile(r"\b(?:\d[ -]?){13,19}\b")


@dataclass
class Redaction:
    text: str
    found: dict[str, int] = field(default_factory=dict)


def redact(text: str) -> Redaction:
    found: dict[str, int] = {}

    def card_sub(m: re.Match) -> str:
        if luhn_valid(m.group(0)):
            found["CARD"] = found.get("CARD", 0) + 1
            return "[CARD]"
        return m.group(0)

    # Cards first: otherwise the PHONE regex could eat part of a card number.
    text = _CARD.sub(card_sub, text)
    for label, pattern in _PATTERNS:
        text, n = pattern.subn(f"[{label}]", text)
        if n:
            found[label] = found.get(label, 0) + n
    return Redaction(text, found)


_MONEY = re.compile(r"\$\s?([\d,]+(?:\.\d{2})?)")
_CLAUSE = re.compile(r"\b([GSF]-\d+)\b")


def check_explanation(text: str, approved_cents: int, allowed_clauses: set[str]) -> list[str]:
    """Return a list of violations (empty = safe to send)."""
    problems = []
    for m in _MONEY.finditer(text):
        cents = round(float(m.group(1).replace(",", "")) * 100)
        if cents > approved_cents:
            problems.append(f"mentions ${cents / 100:,.2f} which exceeds approved ${approved_cents / 100:,.2f}")
    for clause in set(_CLAUSE.findall(text)) - allowed_clauses:
        problems.append(f"cites clause {clause} that was not retrieved (possible hallucination)")
    return problems
