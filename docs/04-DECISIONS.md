# 04 — Architecture Decision Records

Format: **Decision → Why → Rejected alternatives → Cost we accept → 🎓 say this in the interview**

### ADR-001 Domain: insurance claims across Healthcare × Insurance × FinTech
**Why:** a real, regulated, high-value automation target where *safety* matters — the
perfect stage to show production-grade agent engineering. **Rejected:** generic chatbot
(crowded), pure fraud model (no agent/LLM depth). **Cost:** domain learning curve (in 01-RESEARCH).
🎓 "I chose a regulated domain because that's where agent reliability is a hard requirement."

### ADR-002 LangGraph state machine, not a free-roaming ReAct agent
**Why:** predictable, auditable control flow; checkpointing; human-in-the-loop interrupts;
loops where useful. Most-requested agent framework in listings. **Rejected:** ReAct/tool-calling
loop where the LLM picks every step (non-deterministic, hard to audit, can skip compliance
checks); plain Python functions (would have to rebuild checkpoint/resume ourselves).
**Cost:** framework dependency, API churn (v1.x).
🎓 "Autonomy is a dial. In regulated flows I hard-code the edges and give the model autonomy only where errors are cheap."

### ADR-003 Hybrid retrieval (BM25 + dense) with RRF and clause-level chunks
**Why:** codes like `72148` need lexical match; paraphrases need semantics. RRF fuses by rank,
avoiding score normalisation. Chunk = clause → exact citations. **Rejected:** dense-only
(misses codes), fixed 512-token chunks (mixes clauses), LLM re-ranker (cost/latency; good v3).
**Cost:** two indexes to maintain.
🎓 "Dense retrieval is bad at identifiers; that's why production RAG is hybrid."

### ADR-004 Money is computed by deterministic rules in integer cents — never by an LLM
**Why:** exactness, auditability, regulation. **Rejected:** LLM decides coverage (hallucination
risk, unexplainable), float dollars (`0.1+0.2 != 0.3`). **Cost:** policy must also exist in
structured form (`BENEFITS`), kept in sync with the documents.
🎓 "LLMs assist, rules decide money."

### ADR-005 Fraud = explainable rules + IsolationForest (unsupervised)
**Why:** rules catch known schemes with reasons; IsolationForest catches unusual claims
without labelled fraud. **Rejected:** supervised classifier (no reliable labels; biased);
LLM fraud judge (unexplainable, costly). **Cost:** synthetic training data in v1; needs drift monitoring.
🎓 "Fraud labels are rare and delayed, so I start unsupervised and keep humans in the loop."

### ADR-006 Human-in-the-loop via LangGraph `interrupt` + checkpointer
**Why:** pausing mid-graph with state saved, resuming hours later, exactly where it stopped.
**Rejected:** separate review table + re-run whole pipeline (duplicate work, inconsistent
state). **Cost:** node re-execution semantics (code before `interrupt` must be idempotent);
InMemorySaver loses paused claims on restart → PostgresSaver in v2.

### ADR-007 Redact PII at the service boundary, plus a guard node
**Why:** the checkpointer stores the *whole* state at every step; our first version wrote
redacted text to a new key and left the raw notes in `claim`, so PHI landed in every
checkpoint (we hit this bug — Playbook §1). **Rejected:** trusting downstream code to
"not log it". **Cost:** regex false negatives → add NER (Presidio) in v2.
🎓 "Sanitise at the trust boundary, then verify again inside — defense in depth."

### ADR-008 Output guardrail + graceful degradation for the LLM letter
**Why:** the letter is the only LLM-written artefact; it must not promise unapproved money
or cite non-retrieved clauses. Any failure → template. **Rejected:** trusting the model;
making the LLM mandatory. **Cost:** template letters are less friendly.
Server-side refusal fallbacks are ON here (unlike EvalForge) because the goal is a
usable letter, not measuring one exact model.

### ADR-009 OpenTelemetry with GenAI semantic conventions
**Why:** vendor-neutral; standard attribute names; one trace per claim. **Rejected:**
print/log debugging (no causality), vendor SDK lock-in. **Cost:** conventions are
experimental → names centralised in `telemetry.py`.

### ADR-010 MCP server alongside REST
**Why:** REST serves apps; MCP lets *any* AI agent use our tools without custom glue.
Read-only vs state-changing tools separated. **Rejected:** framework-specific tool wrappers
(LangChain tools only work in LangChain). **Cost:** another surface to secure (auth for
remote transports in v2).

### ADR-011 Offline-first: hashing embedder, seeded model, mock-free core
**Why:** tests and CI run in seconds with no keys and no cost; results reproducible.
**Rejected:** calling real embedding/LLM APIs in tests. **Cost:** hashing embeddings are
weaker semantically → swap behind the `Embedder` protocol in production.

### ADR-012 Evaluation: golden set with process metrics + multi-run consistency, as a CI gate
**Why:** outcome accuracy alone hides wrong-reason-right-answer; single runs hide
variability (arXiv 2611.31266). **Cost:** golden set must grow with every production bug.
🎓 "Every bug becomes a golden case; the eval suite is my regression net."
