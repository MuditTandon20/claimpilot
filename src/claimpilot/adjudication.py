"""Deterministic benefit adjudication: what does the plan pay, line by line?

Pure function over (claim, today) -> AdjudicationResult. No LLM, no I/O.
This is the part that moves money, so it must be exact, explainable and
100% unit-testable. (Interview line: "LLMs assist, rules decide money.")
"""

from dataclasses import dataclass, field
from datetime import date

from claimpilot.domain import BENEFITS, CPT_TABLE, Claim


@dataclass
class LineOutcome:
    cpt: str
    billed_cents: int
    allowed_cents: int
    payable_cents: int
    status: str          # paid | denied | pended
    reason: str
    clause: str | None


@dataclass
class AdjudicationResult:
    lines: list[LineOutcome] = field(default_factory=list)
    claim_level_denial: str | None = None
    needs_prior_auth: bool = False

    @property
    def payable_cents(self) -> int:
        return sum(lo.payable_cents for lo in self.lines)

    @property
    def clauses(self) -> set[str]:
        return {lo.clause for lo in self.lines if lo.clause}


def adjudicate(claim: Claim, today: date | None = None) -> AdjudicationResult:
    rules = BENEFITS[claim.plan]
    result = AdjudicationResult()

    # Claim-level check first: timely filing.
    lag = (claim.submitted_date - claim.service_date).days
    if lag > rules["_filing_limit_days"]:
        result.claim_level_denial = f"submitted {lag} days after service (limit {rules['_filing_limit_days']})"
        result.lines = [
            LineOutcome(li.cpt, li.billed_cents, 0, 0, "denied", "late filing", rules["_filing_clause"])
            for li in claim.line_items
        ]
        return result

    paid_codes: set[str] = set()
    for li in claim.line_items:
        ref = CPT_TABLE.get(li.cpt)
        if ref is None:
            result.lines.append(LineOutcome(li.cpt, li.billed_cents, 0, 0, "denied", "unknown CPT code", None))
            continue
        benefit = rules[ref["category"]]
        clause = benefit["clause"]
        if benefit.get("excluded"):
            result.lines.append(LineOutcome(li.cpt, li.billed_cents, 0, 0, "denied", "excluded service", clause))
            continue
        if li.modifier is None and li.cpt in paid_codes:
            result.lines.append(LineOutcome(li.cpt, li.billed_cents, 0, 0, "denied", "duplicate line", "F-2"))
            continue
        if benefit.get("prior_auth") and not claim.prior_auth_number:
            result.needs_prior_auth = True
            result.lines.append(
                LineOutcome(li.cpt, li.billed_cents, 0, 0, "pended", "prior authorization missing", clause)
            )
            continue
        # allowed amount = min(billed, typical, plan cap)
        allowed = min(li.billed_cents, ref["typical_cents"], benefit.get("cap_cents", 10**12))
        # Integer cents + round-half-up on the final multiply only.
        payable = int(allowed * benefit["coinsurance"] + 0.5)
        paid_codes.add(li.cpt)
        result.lines.append(LineOutcome(li.cpt, li.billed_cents, allowed, payable, "paid",
                                        f"covered at {int(benefit['coinsurance'] * 100)}%", clause))
    return result
