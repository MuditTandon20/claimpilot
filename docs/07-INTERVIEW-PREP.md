# 07 — Interview Prep

## 1. Your 60-second pitch
> "I built ClaimPilot, an agentic insurance-claims copilot spanning healthcare, insurance and
> fintech. A LangGraph state machine redacts PHI, adjudicates each line with deterministic
> integer-cent rules, retrieves the governing policy clause with hybrid BM25-plus-vector search
> and a corrective retry loop, scores fraud with explainable rules plus an IsolationForest,
> and pauses risky claims for a human using LangGraph interrupts and checkpoints. Every step
> is an OpenTelemetry span with GenAI semantic conventions, the tools are exposed over MCP,
> and a golden-set eval with multi-run consistency gates CI. The guiding principle:
> LLMs assist, rules decide money, humans own risky calls."

## 2. Whiteboard it (practise drawing in 3 minutes)
`Client → API/MCP → ClaimService → [guard → adjudicate → retrieve⟲ → fraud → (review⏸) → finalize] → response`
plus side boxes: Policy KB (hybrid index), Checkpointer, OTel exporter.

## 3. Likely questions & strong answers
**Agents / LLM**
1. *What is an agent vs a workflow?* — A workflow has code-defined paths; an agent lets the model choose actions. I used a workflow-shaped graph with agentic pieces (query rewriting) because the domain is regulated.
2. *How do you stop hallucinations?* — Don't let the LLM produce facts: rules compute money, RAG supplies clauses, output guardrail verifies amounts & citations, template fallback.
3. *How does human-in-the-loop work in LangGraph?* — `interrupt()` checkpoints state; resume with `Command(resume=…)` on the same `thread_id`; the node re-runs, so pre-interrupt code must be idempotent.
4. *How do you evaluate the agent?* — golden set; outcome metrics (decision, exact payout) + process metrics (retrieval recall) + multi-run consistency; CI gate.
5. *What is MCP and why add it?* — standard JSON-RPC tool protocol; any agent can discover and call our tools; read-only vs state-changing tools separated.

**RAG**
6. *Why hybrid search?* — dense misses identifiers; BM25 misses paraphrases; RRF fuses ranks without score normalisation.
7. *Chunking strategy?* — structure-aware: one clause per chunk → precise citations, no mixed clauses.
8. *What if retrieval misses?* — corrective loop: grade → rewrite → retry (capped); monitor recall.

**ML**
9. *Why IsolationForest?* — unsupervised, works without fraud labels, fast; combined with rules for explainability.
10. *How do you know the model still works next month?* — feature drift (PSI), alert-rate monitoring, reviewer override rate as a feedback label, scheduled retraining.

**Backend / systems**
11. *Why integer cents?* — float rounding errors; round once at the end.
12. *How would you scale to millions of claims/day?* — queue intake, stateless workers, Postgres checkpointer, vector DB, batch scoring, partitioned audit storage (HLD §6).
13. *Observability for agents?* — one trace per claim, span per node, GenAI attributes, token usage on LLM spans, audit log in state.

**QA**
14. *How do you test something non-deterministic?* — make the core deterministic (seeds, pure functions), fake the LLM in tests, assert guardrails, run multi-run evals.
15. *Tell me about a bug you found.* — the PHI-in-checkpoint bug (Playbook §1): symptom, hypothesis, state-history investigation, boundary fix, regression test.

**Security / compliance**
16. *HIPAA-style concerns?* — redact at the boundary, minimise data in traces/logs, audit trail, human review, access control (v2), data retention.

## 4. System-design follow-ups to prepare
* Add a **policy versioning** system: which document version applied on the service date?
* Make reviews **4-eyes** above $50k.
* Multi-tenant: many insurers, each with their own plans (tenant-scoped indexes).
* Replace the hashing embedder with a real model — how do you evaluate the change? (re-run golden set; compare recall; McNemar on paired outcomes — link to EvalForge!)

## 5. Résumé bullets
- Built **ClaimPilot**, an agentic insurance-claims copilot (LangGraph, FastAPI, MCP, OpenTelemetry, scikit-learn) spanning healthcare, insurance and fintech, with human-in-the-loop review via graph interrupts and checkpointing.
- Implemented hybrid RAG (BM25 + vector + Reciprocal Rank Fusion) with a corrective retrieval loop, achieving 100% clause recall on a golden evaluation set gated in CI.
- Designed explainable fraud scoring combining rule-based FWA signals with an IsolationForest anomaly model; deterministic integer-cent adjudication with exact-payout eval gates.
- Found and fixed a PHI leak into the agent's checkpoint store; added redaction at the trust boundary and a regression test scanning all checkpoints.

## 6. Extension exercises (each = a new talking point)
1. PostgresSaver checkpointer + docker-compose.
2. Real embeddings + pgvector; compare recall vs hashing embedder.
3. Presidio NER for names/addresses.
4. Streamable-HTTP MCP transport with auth.
5. Reviewer UI (Streamlit/Next.js) showing reasons, citations, trace link.
6. PSI drift job + alert.
7. LLM-generated synthetic claims to grow the golden set (then human-verify labels).
