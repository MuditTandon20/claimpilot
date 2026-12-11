"""Offline evaluation harness: `claimpilot-eval` (exit 1 if any gate fails -> CI).

Metrics (process-level, not just outcome — per enterprise agent-eval research):
* decision_accuracy     — status matches the golden label
* payout_accuracy       — exact cents match (money must be EXACT, not 'close')
* retrieval_recall      — every clause the decision depends on was retrieved
* consistency           — N repeated runs give identical decisions/citations.
                          Agentic systems must be evaluated over MULTIPLE runs;
                          a single run hides variability (arXiv 2611.31266).
"""

import argparse
import json
import sys
from importlib import resources

from claimpilot.agent import ClaimService
from claimpilot.domain import Claim
from claimpilot.rag import HybridIndex


def load_golden() -> list[dict]:
    return json.loads((resources.files("claimpilot") / "data" / "golden" / "claims.json").read_text("utf-8"))


def run_eval(runs: int = 3) -> dict:
    index = HybridIndex.from_package_data()
    rows, signatures = [], {}
    for r in range(runs):
        svc = ClaimService(index)  # fresh checkpointer per run
        for case in load_golden():
            claim = Claim.model_validate(case["claim"])
            out = svc.submit(claim)
            cited = {c["clause"] for c in out["citations"]}
            sig = (out["status"], out["payable_cents"], tuple(sorted(cited)))
            signatures.setdefault(case["name"], set()).add(sig)
            if r == 0:
                exp = case["expect"]
                rows.append({
                    "case": case["name"],
                    "status_ok": out["status"] == exp["status"],
                    "payout_ok": "payable_cents" not in exp or out["payable_cents"] == exp["payable_cents"],
                    "recall": len(set(exp["clauses"]) & cited) / len(exp["clauses"]),
                    "got": f"{out['status']} {out['payable_cents']}",
                    "missing_clauses": sorted(set(exp["clauses"]) - cited),
                })
    n = len(rows)
    return {
        "rows": rows,
        "decision_accuracy": sum(r["status_ok"] for r in rows) / n,
        "payout_accuracy": sum(r["payout_ok"] for r in rows) / n,
        "retrieval_recall": sum(r["recall"] for r in rows) / n,
        "consistency": sum(len(s) == 1 for s in signatures.values()) / len(signatures),
    }


GATES = {"decision_accuracy": 1.0, "payout_accuracy": 1.0, "retrieval_recall": 0.95, "consistency": 1.0}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="claimpilot-eval")
    p.add_argument("--runs", type=int, default=3)
    args = p.parse_args(argv)
    res = run_eval(args.runs)
    print(f"{'case':<42} {'status':<6} {'payout':<6} {'recall':<6} got")
    for r in res["rows"]:
        missing = f"missing {r['missing_clauses']}" if r["missing_clauses"] else ""
        print(f"{r['case']:<42} {'ok' if r['status_ok'] else 'FAIL':<6} {'ok' if r['payout_ok'] else 'FAIL':<6} "
              f"{r['recall']:<6.2f} {r['got']} {missing}")
    failed = False
    print()
    for metric, gate in GATES.items():
        ok = res[metric] >= gate
        failed |= not ok
        print(f"{metric:<18} {res[metric]:.3f}  (gate {gate})  {'PASS' if ok else 'FAIL'}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":  # pragma: no cover
    main()
