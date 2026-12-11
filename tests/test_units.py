"""Unit tests for the pure, deterministic core: money, retrieval, guardrails, fraud."""

import pytest
from conftest import make_claim
from pydantic import ValidationError

from claimpilot.adjudication import adjudicate
from claimpilot.fraud import extract_features, score_claim
from claimpilot.guardrails import check_explanation, luhn_valid, redact
from claimpilot.rag import BM25, HybridIndex, chunk_markdown, rrf, tokenize


# ---------------------------------------------------------------- adjudication (money)
@pytest.mark.parametrize("plan,cpt,billed,expected", [
    ("gold", "99285", 85000, 85000),     # ER 100%, billed < typical
    ("silver", "99285", 85000, 68000),   # ER 80%
    ("gold", "97110", 20000, 8100),      # allowed = min(billed, typical 9000, cap 15000) * 0.9
    ("silver", "97110", 30000, 6300),    # typical 9000 < cap 12000 -> 9000 * 0.7
    ("gold", "80053", 1000, 1000),       # billed below typical -> pay billed
])
def test_payable_amounts(plan, cpt, billed, expected):
    res = adjudicate(make_claim(plan=plan, line_items=[{"cpt": cpt, "billed_cents": billed}]))
    assert res.payable_cents == expected


def test_rounding_is_half_up_on_cents():
    # 99213 typical 11000 * 0.7 = 7700 exactly; use billed 10001 -> 7000.7 -> 7001
    res = adjudicate(make_claim(plan="silver", line_items=[{"cpt": "99213", "billed_cents": 10001}]))
    assert res.payable_cents == 7001


def test_late_filing_denies_every_line():
    res = adjudicate(make_claim(plan="silver", service_date="2026-01-01", submitted_date="2026-05-01"))
    assert res.claim_level_denial and res.payable_cents == 0 and res.clauses == {"S-7"}


def test_filing_limit_boundary():
    # exactly 90 days is on time for silver; 91 is late
    on_time = adjudicate(make_claim(plan="silver", service_date="2026-01-01", submitted_date="2026-04-01"))
    late = adjudicate(make_claim(plan="silver", service_date="2026-01-01", submitted_date="2026-04-02"))
    assert on_time.claim_level_denial is None and late.claim_level_denial


def test_duplicate_lines_paid_once_unless_modifier():
    dup = [{"cpt": "85025", "billed_cents": 2500}] * 2
    assert adjudicate(make_claim(line_items=dup)).payable_cents == 2500
    with_mod = [{"cpt": "85025", "billed_cents": 2500}, {"cpt": "85025", "billed_cents": 2500, "modifier": "91"}]
    assert adjudicate(make_claim(line_items=with_mod)).payable_cents == 5000


def test_prior_auth_pends_not_denies():
    res = adjudicate(make_claim(line_items=[{"cpt": "70551", "billed_cents": 100000}]))
    assert res.needs_prior_auth and res.lines[0].status == "pended"


def test_unknown_cpt_denied():
    res = adjudicate(make_claim(line_items=[{"cpt": "12345", "billed_cents": 100}]))
    assert res.lines[0].reason == "unknown CPT code"


def test_claim_validation():
    with pytest.raises(ValidationError):
        make_claim(submitted_date="2026-10-01")  # before service date
    with pytest.raises(ValidationError):
        make_claim(line_items=[{"cpt": "ABC", "billed_cents": 1}])
    with pytest.raises(ValidationError):
        make_claim(line_items=[{"cpt": "99213", "billed_cents": -5}])


# ---------------------------------------------------------------- retrieval
def test_chunking_by_clause():
    chunks = chunk_markdown("doc", "# T\n## A-1 First\nalpha\n## A-2 Second\nbeta")
    assert [c.id for c in chunks] == ["A-1", "A-2"] and "beta" in chunks[1].text


def test_tokenize_keeps_codes():
    assert "72148" in tokenize("MRI CPT 72148") and "z00.00" in tokenize("ICD Z00.00")


def test_bm25_prefers_exact_code():
    bm = BM25([tokenize("cpt 97110 therapy"), tokenize("cpt 70551 mri brain")])
    s = bm.scores(tokenize("70551"))
    assert s[1] > s[0] == 0


def test_rrf_rewards_agreement():
    fused = rrf([[0, 1, 2], [1, 0, 2]])
    assert fused[0] == pytest.approx(fused[1]) and fused[0] > fused[2]


def test_hybrid_search_respects_plan_filter(index: HybridIndex):
    hits = index.search("MRI lumbar spine prior authorization", k=3, docs={"silver_plan"})
    assert hits and all(h.chunk.doc == "silver_plan" for h in hits)
    assert hits[0].chunk.id == "S-4"


def test_hybrid_search_semantic_and_lexical(index: HybridIndex):
    assert index.search("CPT 15788", k=1, docs={"gold_plan"})[0].chunk.id == "G-6"
    assert index.search("how late can I submit a claim filing limit", k=1, docs={"gold_plan"})[0].chunk.id == "G-7"


def test_search_with_no_allowed_docs(index: HybridIndex):
    assert index.search("anything", docs={"nope"}) == []


# ---------------------------------------------------------------- guardrails
def test_luhn():
    assert luhn_valid("4111 1111 1111 1111")
    assert not luhn_valid("4111 1111 1111 1112")


def test_redaction_covers_pii_but_not_random_numbers():
    r = redact("SSN 123-45-6789, card 4111-1111-1111-1111, mail a.b@x.com, call (555) 123-4567, "
               "DOB: 01/02/1990, claim ref 1234567890123")
    assert r.found == {"CARD": 1, "SSN": 1, "EMAIL": 1, "PHONE": 1, "DOB": 1}
    assert "123-45-6789" not in r.text and "4111" not in r.text and "1234567890123" in r.text


def test_output_guardrail_catches_overpromise_and_fake_clause():
    problems = check_explanation("We will pay $500.00 per clause G-9.", approved_cents=21600, allowed_clauses={"G-2"})
    assert len(problems) == 2
    assert check_explanation("We will pay $216.00 per G-2.", 21600, {"G-2"}) == []


# ---------------------------------------------------------------- fraud
def test_fraud_features_and_rules():
    c = make_claim(plan="silver", diagnosis_codes=["J00"], line_items=[{"cpt": "99215", "billed_cents": 90000}])
    f = extract_features(c)
    assert f["upcoding"] == 1 and f["max_charge_ratio"] > 3
    s = score_claim(c)
    assert s.risk >= 0.7 and any(r.startswith("F-1") for r in s.reasons) and any(r.startswith("F-3") for r in s.reasons)


def test_normal_claim_low_risk():
    s = score_claim(make_claim())
    assert s.risk < 0.4 and not any(r.startswith("F-") for r in s.reasons)


def test_fraud_scoring_is_deterministic():
    c = make_claim(line_items=[{"cpt": "99285", "billed_cents": 400000}])
    assert score_claim(c).risk == score_claim(c).risk
