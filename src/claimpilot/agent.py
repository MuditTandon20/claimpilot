"""The claims agent, as an explicit LangGraph state machine.

    START → guard_input → adjudicate → retrieve_policy ⟲(corrective retry) → score_fraud
          → route ──(risky)──→ human_review [interrupt ⏸] ─┐
                  └─(safe)───────────────────────────────── → finalize → END

WHY a graph instead of a free-roaming "LLM decides the next tool" agent (ADR-002):
in regulated industries the control flow must be predictable and auditable.
LangGraph gives us agent-style features — shared state, loops (corrective RAG),
human-in-the-loop interrupts, checkpointed resumability — while WE decide the
edges. Autonomy is added only where it's safe (retrieval query rewriting).

Every node runs inside an OpenTelemetry span and appends to an audit log.
"""

import operator
from typing import Annotated, Any, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from claimpilot import telemetry as T
from claimpilot.adjudication import adjudicate
from claimpilot.domain import CPT_TABLE, HUMAN_REVIEW_RISK, HUMAN_REVIEW_TOTAL_CENTS, Claim, Decision
from claimpilot.explain import explain
from claimpilot.fraud import score_claim
from claimpilot.guardrails import redact
from claimpilot.rag import HybridIndex

MAX_RETRIEVAL_ATTEMPTS = 2


class ClaimState(TypedDict, total=False):
    claim: dict
    redacted_notes: str
    pii_found: dict
    adjudication: dict
    retrieval: list[dict]
    retrieval_attempts: int
    fraud: dict
    route_reasons: list[str]
    review: dict | None
    decision: str
    payable_cents: int
    explanation: str
    explanation_source: str
    # Reducer: each node RETURNS new audit lines and LangGraph appends them.
    # Without a reducer, concurrent/parallel nodes would overwrite each other.
    audit: Annotated[list[str], operator.add]


def _claim(state: ClaimState) -> Claim:
    return Claim.model_validate(state["claim"])


def review_reasons(state: ClaimState) -> list[str]:
    """Fraud guideline F-4 as a pure function of state (unit-testable)."""
    reasons = []
    if _claim(state).total_billed_cents > HUMAN_REVIEW_TOTAL_CENTS:
        reasons.append("F-4 total billed above $5,000")
    if state["fraud"]["risk"] >= HUMAN_REVIEW_RISK:
        reasons.append(f"F-4 fraud risk {state['fraud']['risk']} >= {HUMAN_REVIEW_RISK}")
    if state["adjudication"]["needs_prior_auth"]:
        reasons.append("F-4 prior authorization missing")
    return reasons


def build_graph(index: HybridIndex, checkpointer=None):
    def traced(name: str):
        def deco(fn):
            def wrapper(state: ClaimState) -> dict[str, Any]:
                with T.span(f"node {name}", **{T.OP: "execute_tool", T.TOOL: name,
                                                "claimpilot.claim_id": state["claim"]["claim_id"]}):
                    return fn(state)
            wrapper.__name__ = name
            return wrapper
        return deco

    @traced("guard_input")
    def guard_input(state: ClaimState):
        # Defense in depth: the service boundary already redacted the notes BEFORE
        # the first checkpoint was written; this node re-scans and must find nothing.
        r = redact(state["claim"].get("notes", ""))
        found = dict(state.get("pii_found") or {})
        for k, v in r.found.items():
            found[k] = found.get(k, 0) + v
        return {"redacted_notes": r.text, "pii_found": found,
                "audit": [f"guard_input: {sum(found.values())} PII item(s) redacted {found}"]}

    @traced("adjudicate")
    def adjudicate_node(state: ClaimState):
        res = adjudicate(_claim(state))
        lines = [vars(lo) for lo in res.lines]
        return {"adjudication": {"lines": lines, "payable_cents": res.payable_cents,
                                 "claim_level_denial": res.claim_level_denial,
                                 "needs_prior_auth": res.needs_prior_auth,
                                 "clauses": sorted(res.clauses)},
                "audit": [f"adjudicate: payable={res.payable_cents} cents, needs_prior_auth={res.needs_prior_auth}"]}

    @traced("retrieve_policy")
    def retrieve_policy(state: ClaimState):
        """Corrective RAG (CRAG-style): retrieve → grade → rewrite query → retry.

        Grader is deterministic: every clause the adjudicator relied on must be
        present in the retrieved evidence. A missing clause means the citation
        would be unsupported, so we rewrite the query toward what's missing.
        """
        claim = _claim(state)
        plan_doc = f"{claim.plan.value}_plan"
        needed = set(state["adjudication"]["clauses"])
        codes = " ".join(f"CPT {li.cpt} {CPT_TABLE.get(li.cpt, {}).get('name', '')}" for li in claim.line_items)
        query = f"{claim.plan.value} plan coverage {codes}"
        attempts, hits, audit = 0, [], []
        while True:
            attempts += 1
            k = max(3, len(needed))
            hits = index.search(query, k=k, docs={plan_doc, "fraud_guidelines"})
            got = {h.chunk.id for h in hits}
            missing = needed - got
            audit.append(f"retrieve_policy: attempt {attempts} got={sorted(got)} missing={sorted(missing)}")
            if not missing or attempts >= MAX_RETRIEVAL_ATTEMPTS:
                break
            # Query rewrite: target the missing clauses' topics explicitly.
            query = " ".join(f"clause {c}" for c in sorted(missing)) + " " + codes
        return {"retrieval": [{"clause": h.chunk.id, "doc": h.chunk.doc, "title": h.chunk.title,
                               "score": round(h.score, 5), "text": h.chunk.text} for h in hits],
                "retrieval_attempts": attempts, "audit": audit}

    @traced("score_fraud")
    def score_fraud(state: ClaimState):
        fs = score_claim(_claim(state))
        return {"fraud": {"risk": fs.risk, "ml_anomaly": fs.ml_anomaly, "reasons": fs.reasons,
                          "features": fs.features},
                "audit": [f"score_fraud: risk={fs.risk} reasons={fs.reasons}"]}

    def route(state: ClaimState) -> str:
        # Routing functions must be PURE: LangGraph does not persist mutations made
        # here (a classic bug: "I set state['x'] in my router and it vanished").
        return "human_review" if review_reasons(state) else "finalize"

    @traced("human_review")
    def human_review(state: ClaimState):
        claim = _claim(state)
        reasons = review_reasons(state)
        # ⏸ Execution stops here and the state is checkpointed. On resume, LangGraph
        # RE-RUNS this node from the top and `interrupt` returns the human's answer —
        # so everything before `interrupt` must be side-effect free (idempotent).
        answer = interrupt({"claim_id": claim.claim_id, "reasons": reasons,
                            "payable_cents": state["adjudication"]["payable_cents"],
                            "fraud": state["fraud"]})
        action = answer.get("action")
        if action not in ("approve", "deny"):
            raise ValueError("review action must be 'approve' or 'deny'")
        return {"route_reasons": reasons, "review": answer,
                "audit": [f"human_review: {answer.get('reviewer', '?')} chose {action}: {answer.get('note', '')}"]}

    @traced("finalize")
    def finalize(state: ClaimState):
        adj = state["adjudication"]
        lines, payable = adj["lines"], adj["payable_cents"]
        review = state.get("review")
        if review and review["action"] == "deny":
            decision, payable = Decision.DENIED, 0
        elif adj["claim_level_denial"] or payable == 0:
            decision = Decision.DENIED
        elif all(lo["status"] == "paid" for lo in lines):
            decision = Decision.APPROVED
        else:
            decision = Decision.PARTIAL
        allowed = {r["clause"] for r in state["retrieval"]}
        text, source = explain(decision.value, lines, payable, allowed)
        return {"decision": decision.value, "payable_cents": payable, "explanation": text,
                "explanation_source": source,
                "audit": [f"finalize: decision={decision.value} payable={payable} explanation={source}"]}

    g = StateGraph(ClaimState)
    for name, fn in [("guard_input", guard_input), ("adjudicate", adjudicate_node),
                     ("retrieve_policy", retrieve_policy), ("score_fraud", score_fraud),
                     ("human_review", human_review), ("finalize", finalize)]:
        g.add_node(name, fn)
    g.add_edge(START, "guard_input")
    g.add_edge("guard_input", "adjudicate")
    g.add_edge("adjudicate", "retrieve_policy")
    g.add_edge("retrieve_policy", "score_fraud")
    g.add_conditional_edges("score_fraud", route, {"human_review": "human_review", "finalize": "finalize"})
    g.add_edge("human_review", "finalize")
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver())


class ClaimService:
    """Application service wrapping the graph. thread_id = claim_id, so each
    claim has its own checkpointed conversation-state that can pause & resume."""

    def __init__(self, index: HybridIndex | None = None, checkpointer=None):
        self.graph = build_graph(index or HybridIndex.from_package_data(), checkpointer)

    @staticmethod
    def _cfg(claim_id: str) -> dict:
        return {"configurable": {"thread_id": claim_id}}

    def submit(self, claim: Claim) -> dict:
        # Redact BEFORE invoke: the checkpointer persists the WHOLE state at every step.
        # The first version redacted inside a node into a new key and left the raw notes
        # in `claim`, so PHI was stored in every checkpoint (docs/06-DEBUGGING-PLAYBOOK §1).
        r = redact(claim.notes)
        safe = claim.model_copy(update={"notes": r.text})
        with T.span("invoke_agent claimpilot", **{T.OP: "invoke_agent", T.AGENT: "claimpilot",
                                                  "claimpilot.claim_id": claim.claim_id}):
            self.graph.invoke({"claim": safe.model_dump(mode="json"), "pii_found": r.found, "audit": []},
                              self._cfg(claim.claim_id))
        return self.status(claim.claim_id)

    def review(self, claim_id: str, action: str, reviewer: str, note: str = "") -> dict:
        if self.status(claim_id)["status"] != Decision.PENDING_REVIEW.value:
            raise LookupError("claim is not awaiting review")
        with T.span("resume_agent claimpilot", **{T.OP: "invoke_agent", T.AGENT: "claimpilot",
                                                  "claimpilot.claim_id": claim_id}):
            self.graph.invoke(Command(resume={"action": action, "reviewer": reviewer, "note": note}),
                              self._cfg(claim_id))
        return self.status(claim_id)

    def status(self, claim_id: str) -> dict:
        snap = self.graph.get_state(self._cfg(claim_id))
        if not snap.values:
            raise KeyError(claim_id)
        v = snap.values
        pending = "human_review" in snap.next
        out = {
            "claim_id": claim_id,
            "status": Decision.PENDING_REVIEW.value if pending else v.get("decision"),
            "payable_cents": v.get("payable_cents", v.get("adjudication", {}).get("payable_cents")),
            "lines": v.get("adjudication", {}).get("lines", []),
            "fraud": v.get("fraud"),
            "citations": [{k: r[k] for k in ("clause", "doc", "title")} for r in v.get("retrieval", [])],
            "retrieval_attempts": v.get("retrieval_attempts"),
            "pii_found": v.get("pii_found"),
            "review_reasons": [i.value["reasons"] for i in snap.interrupts][0] if pending else v.get("route_reasons"),
            "review": v.get("review"),
            "explanation": v.get("explanation"),
            "explanation_source": v.get("explanation_source"),
            "audit": v.get("audit", []),
        }
        return out
