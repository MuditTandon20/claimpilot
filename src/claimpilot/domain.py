"""Domain models + reference data (the 'ubiquitous language' of the business).

Three industries meet here:
* Healthcare — CPT (procedure) and ICD-10 (diagnosis) codes, medical necessity.
* Insurance  — plans, coinsurance, limits, exclusions, prior authorization.
* FinTech    — payable amount computation, fraud/anomaly scoring, audit trail.

Money is handled as integer CENTS. Floats can't represent 0.1 exactly; summing
float dollars across thousands of line items drifts. Every payments company
(Stripe, Adyen) stores minor units for this reason. (Interview favourite.)
"""

from datetime import date
from enum import Enum

from pydantic import BaseModel, Field, field_validator


class Plan(str, Enum):
    GOLD = "gold"
    SILVER = "silver"


class LineItem(BaseModel):
    cpt: str = Field(pattern=r"^\d{5}$", description="CPT procedure code")
    description: str = ""
    billed_cents: int = Field(gt=0)
    modifier: str | None = None


class Claim(BaseModel):
    claim_id: str = Field(min_length=1, max_length=64)
    member_id: str
    plan: Plan
    provider_id: str
    service_date: date
    submitted_date: date
    diagnosis_codes: list[str] = Field(min_length=1)
    line_items: list[LineItem] = Field(min_length=1, max_length=50)
    prior_auth_number: str | None = None
    notes: str = ""  # free text from provider: may contain PII -> redacted before any LLM sees it

    @field_validator("submitted_date")
    @classmethod
    def not_before_service(cls, v: date, info):
        sd = info.data.get("service_date")
        if sd and v < sd:
            raise ValueError("submitted_date cannot be before service_date")
        return v

    @property
    def total_billed_cents(self) -> int:
        return sum(li.billed_cents for li in self.line_items)


class Decision(str, Enum):
    APPROVED = "approved"
    PARTIAL = "partially_approved"
    DENIED = "denied"
    PENDING_REVIEW = "pending_human_review"


# --- Reference data (in production: a terminology service / database) ---------
# typical allowed amount per CPT, in cents (used for coverage caps + anomaly detection)
CPT_TABLE: dict[str, dict] = {
    "99284": {"name": "ED visit, high severity", "typical_cents": 60_000, "category": "emergency"},
    "99285": {"name": "ED visit, highest severity", "typical_cents": 90_000, "category": "emergency"},
    "99213": {"name": "Office visit, low complexity", "typical_cents": 11_000, "category": "office"},
    "99214": {"name": "Office visit, moderate complexity", "typical_cents": 16_000, "category": "office"},
    "99215": {"name": "Office visit, high complexity", "typical_cents": 22_000, "category": "office"},
    "97110": {"name": "Therapeutic exercise", "typical_cents": 9_000, "category": "physical_therapy"},
    "70551": {"name": "MRI brain without contrast", "typical_cents": 120_000, "category": "imaging"},
    "72148": {"name": "MRI lumbar spine without contrast", "typical_cents": 100_000, "category": "imaging"},
    "80053": {"name": "Comprehensive metabolic panel", "typical_cents": 4_000, "category": "lab"},
    "85025": {"name": "Complete blood count", "typical_cents": 2_500, "category": "lab"},
    "15780": {"name": "Dermabrasion", "typical_cents": 150_000, "category": "cosmetic"},
    "15788": {"name": "Chemical peel", "typical_cents": 80_000, "category": "cosmetic"},
}

ROUTINE_DIAGNOSES = {"J00", "Z00.00", "Z00.01", "J06.9"}  # cold, routine exam, URI

# Structured benefit rules = the machine-readable twin of the policy markdown.
# RAG is used to *cite* the clause for explainability; the payout math uses these
# deterministic rules. Never let an LLM do arithmetic on money. (ADR-004)
BENEFITS: dict[Plan, dict[str, dict]] = {
    Plan.GOLD: {
        "emergency": {"coinsurance": 1.00, "clause": "G-1"},
        "office": {"coinsurance": 0.90, "clause": "G-2"},
        "physical_therapy": {"coinsurance": 0.90, "cap_cents": 15_000, "clause": "G-3"},
        "imaging": {"coinsurance": 0.90, "prior_auth": True, "clause": "G-4"},
        "lab": {"coinsurance": 1.00, "clause": "G-5"},
        "cosmetic": {"excluded": True, "clause": "G-6"},
        "_filing_limit_days": 180,
        "_filing_clause": "G-7",
    },
    Plan.SILVER: {
        "emergency": {"coinsurance": 0.80, "clause": "S-1"},
        "office": {"coinsurance": 0.70, "clause": "S-2"},
        "physical_therapy": {"coinsurance": 0.70, "cap_cents": 12_000, "clause": "S-3"},
        "imaging": {"coinsurance": 0.70, "prior_auth": True, "clause": "S-4"},
        "lab": {"coinsurance": 0.80, "clause": "S-5"},
        "cosmetic": {"excluded": True, "clause": "S-6"},
        "_filing_limit_days": 90,
        "_filing_clause": "S-7",
    },
}

HUMAN_REVIEW_TOTAL_CENTS = 500_000  # $5,000 (fraud guideline F-4)
HUMAN_REVIEW_RISK = 0.7
