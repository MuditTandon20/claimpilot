"""Fraud, Waste & Abuse (FWA) risk scoring = explainable rules + unsupervised ML.

WHY both (ADR-005):
* Rules encode KNOWN fraud patterns (upcoding, duplicates) — precise, explainable,
  and regulators/auditors can read them. But they never catch new patterns.
* IsolationForest flags claims that are simply UNUSUAL versus normal traffic,
  without needing labelled fraud (labels are scarce, delayed and biased in the
  real world — most fraud is never confirmed). It catches the unknown unknowns.
* Final risk = rule evidence + a smaller ML weight, with human-readable reasons.
  A model that says "0.83" without reasons can't be used to deny a claim.

IsolationForest intuition: anomalies are 'few and different', so random axis-
aligned splits isolate them in FEWER steps. Short average path length => anomaly.
"""

import math
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from sklearn.ensemble import IsolationForest

from claimpilot.domain import CPT_TABLE, ROUTINE_DIAGNOSES, Claim

FEATURES = ["max_charge_ratio", "n_lines", "duplicate_lines", "submission_lag_days", "upcoding", "log_total"]


def extract_features(claim: Claim) -> dict[str, float]:
    ratios = [li.billed_cents / CPT_TABLE[li.cpt]["typical_cents"] for li in claim.line_items if li.cpt in CPT_TABLE]
    seen: dict[str, int] = {}
    for li in claim.line_items:
        if li.modifier is None:
            seen[li.cpt] = seen.get(li.cpt, 0) + 1
    duplicates = sum(n - 1 for n in seen.values() if n > 1)
    routine_only = set(claim.diagnosis_codes) <= ROUTINE_DIAGNOSES
    upcoding = any(li.cpt == "99215" for li in claim.line_items) and routine_only
    return {
        "max_charge_ratio": max(ratios, default=1.0),
        "n_lines": float(len(claim.line_items)),
        "duplicate_lines": float(duplicates),
        "submission_lag_days": float((claim.submitted_date - claim.service_date).days),
        "upcoding": float(upcoding),
        "log_total": math.log10(claim.total_billed_cents),
    }


@lru_cache(maxsize=1)
def _model() -> IsolationForest:
    """Train on synthetic 'normal' traffic. Seeded => deterministic tests.
    In production: train on last N months of paid claims, version the model,
    and monitor feature drift (PSI) — see docs/06-DEBUGGING-PLAYBOOK."""
    rng = np.random.default_rng(42)
    n = 2000
    x = np.column_stack([
        rng.lognormal(mean=0.0, sigma=0.2, size=n),       # charges near typical
        rng.integers(1, 5, size=n).astype(float),          # 1-4 lines
        np.zeros(n),                                       # no duplicates
        rng.integers(1, 60, size=n).astype(float),         # submitted within 2 months
        np.zeros(n),                                       # no upcoding
        rng.normal(4.6, 0.5, size=n),                      # ~$400 typical totals
    ])
    return IsolationForest(n_estimators=200, contamination="auto", random_state=42).fit(x)


@dataclass
class FraudScore:
    risk: float
    ml_anomaly: float
    reasons: list[str] = field(default_factory=list)
    features: dict[str, float] = field(default_factory=dict)


def score_claim(claim: Claim) -> FraudScore:
    f = extract_features(claim)
    reasons: list[str] = []
    rule_risk = 0.0
    if f["upcoding"]:
        rule_risk += 0.35
        reasons.append("F-1 possible upcoding: CPT 99215 billed with only routine diagnoses")
    if f["duplicate_lines"]:
        rule_risk += 0.40
        reasons.append(f"F-2 {int(f['duplicate_lines'])} duplicate line(s) without modifier")
    if f["max_charge_ratio"] > 3:
        rule_risk += 0.40
        reasons.append(f"F-3 charge is {f['max_charge_ratio']:.1f}x the typical amount")

    x = np.array([[f[k] for k in FEATURES]])
    # decision_function: >0 inlier, <0 outlier. Squash to [0,1] with a sigmoid.
    df = float(_model().decision_function(x)[0])
    ml_anomaly = 1 / (1 + math.exp(12 * df))
    if ml_anomaly > 0.6:
        reasons.append(f"ML: claim profile is unusual versus normal traffic (anomaly={ml_anomaly:.2f})")

    risk = min(1.0, rule_risk + 0.3 * ml_anomaly)
    return FraudScore(round(risk, 3), round(ml_anomaly, 3), reasons, f)
