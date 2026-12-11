"""Integration tests: LangGraph agent (incl. human-in-the-loop), REST API, MCP tools,
tracing and the eval harness."""

import asyncio

import pytest
from conftest import make_claim
from fastapi.testclient import TestClient

from claimpilot import mcp_server
from claimpilot.api import create_app
from claimpilot.evals import GATES, run_eval

RISKY = dict(plan="silver", diagnosis_codes=["J00"], line_items=[{"cpt": "99215", "billed_cents": 90000}])


# ---------------------------------------------------------------- agent
def test_happy_path_auto_approves_and_redacts(service):
    out = service.submit(make_claim(notes="member SSN 123-45-6789"))
    # allowed = min(billed 15000, typical 16000) = 15000; gold office 90% -> 13500
    assert out["status"] == "approved" and out["payable_cents"] == 13500
    assert out["pii_found"] == {"SSN": 1}
    assert "G-2" in {c["clause"] for c in out["citations"]}
    assert [a.split(":")[0] for a in out["audit"]] == ["guard_input", "adjudicate", "retrieve_policy",
                                                     "score_fraud", "finalize"]


def test_raw_pii_never_reaches_the_checkpoint_store(service):
    """Regression test: raw PHI must not be persisted in ANY checkpoint (the first
    version left it in `claim.notes`, copied forward into every step)."""
    service.submit(make_claim(claim_id="pii1", notes="SSN 123-45-6789 card 4111 1111 1111 1111"))
    history = list(service.graph.get_state_history({"configurable": {"thread_id": "pii1"}}))
    assert len(history) > 1
    for snap in history:
        dumped = str(snap.values)
        assert "123-45-6789" not in dumped and "4111 1111" not in dumped


def test_risky_claim_pauses_then_resumes_on_approval(service):
    out = service.submit(make_claim(claim_id="r1", **RISKY))
    assert out["status"] == "pending_human_review"
    assert any("fraud risk" in r for r in out["review_reasons"])
    done = service.review("r1", "approve", "alice", "verified with provider")
    assert done["status"] == "approved" and done["payable_cents"] == 15400
    assert done["review"]["reviewer"] == "alice"


def test_reviewer_denial_zeroes_payment(service):
    service.submit(make_claim(claim_id="r2", **RISKY))
    done = service.review("r2", "deny", "bob")
    assert done["status"] == "denied" and done["payable_cents"] == 0


def test_cannot_review_a_claim_not_waiting(service):
    service.submit(make_claim(claim_id="ok1"))
    with pytest.raises(LookupError):
        service.review("ok1", "approve", "alice")


def test_corrective_retrieval_retries_when_clause_missing(service):
    # Late filing depends on clause S-7, which a code-centric first query rarely finds.
    out = service.submit(make_claim(claim_id="late", plan="silver", service_date="2026-01-01",
                                    submitted_date="2026-06-01"))
    assert "S-7" in {c["clause"] for c in out["citations"]}
    assert out["status"] == "denied"
    assert out["retrieval_attempts"] >= 1


def test_every_node_emits_a_span_with_genai_attributes(service, spans):
    service.submit(make_claim(claim_id="trace1"))
    names = [s.name for s in spans.get_finished_spans()]
    assert "invoke_agent claimpilot" in names
    for node in ["guard_input", "adjudicate", "retrieve_policy", "score_fraud", "finalize"]:
        assert f"node {node}" in names
    node_span = next(s for s in spans.get_finished_spans() if s.name == "node adjudicate")
    assert node_span.attributes["gen_ai.tool.name"] == "adjudicate"
    root = next(s for s in spans.get_finished_spans() if s.name == "invoke_agent claimpilot")
    assert node_span.context.trace_id == root.context.trace_id  # one trace per claim


# ---------------------------------------------------------------- REST API
@pytest.fixture
def client(service):
    return TestClient(create_app(service))


def test_api_lifecycle(client):
    body = make_claim(claim_id="api1", **RISKY).model_dump(mode="json")
    r = client.post("/v1/claims", json=body)
    assert r.status_code == 201 and r.json()["status"] == "pending_human_review"
    assert client.post("/v1/claims", json=body).status_code == 409  # duplicate submission
    r = client.post("/v1/claims/api1/review", json={"action": "approve", "reviewer": "alice"})
    assert r.json()["status"] == "approved"
    assert client.post("/v1/claims/api1/review", json={"action": "approve", "reviewer": "a"}).status_code == 409
    assert client.get("/v1/claims/api1").json()["payable_cents"] == 15400


def test_api_errors(client):
    assert client.get("/v1/claims/nope").status_code == 404
    assert client.post("/v1/claims/nope/review", json={"action": "approve", "reviewer": "a"}).status_code == 404
    assert client.post("/v1/claims", json={"claim_id": "x"}).status_code == 422
    assert client.post("/v1/claims/x/review", json={"action": "maybe", "reviewer": "a"}).status_code == 422
    assert client.get("/healthz").json()["status"] == "ok"


# ---------------------------------------------------------------- MCP
def test_mcp_tools_listed_and_callable():
    async def go():
        tools = {t.name for t in await mcp_server.server.list_tools()}
        assert {"search_policy", "lookup_cpt", "estimate_claim", "submit_claim"} <= tools
        return await mcp_server.server.call_tool("lookup_cpt", {"cpt": "70551"})

    result = asyncio.run(go())
    assert "MRI brain" in str(result)


def test_mcp_search_policy_and_estimate():
    hits = mcp_server.search_policy("cosmetic chemical peel", plan="gold", k=1)
    assert hits[0]["clause"] == "G-6"
    est = mcp_server.estimate_claim(make_claim(**RISKY).model_dump(mode="json"))
    assert est["payable_usd"] == 154.0 and est["fraud_risk"] >= 0.7


# ---------------------------------------------------------------- evals as a test (CI gate)
def test_golden_eval_meets_all_gates():
    res = run_eval(runs=2)
    for metric, gate in GATES.items():
        assert res[metric] >= gate, (metric, res[metric], res["rows"])
