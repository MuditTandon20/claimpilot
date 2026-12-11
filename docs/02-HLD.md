# 02 — High-Level Design

## 1. Problem
An insurer receives medical claims. Each must be checked against the member's plan,
paid correctly to the cent, screened for fraud, and explained to the member — fast,
but with humans in control of risky decisions and a full audit trail for regulators.

## 2. Requirements
**Functional:** submit claim · adjudicate per line · cite policy clauses · fraud score
with reasons · pause risky claims for a human · resume after review · member letter ·
expose tools to other AI agents (MCP) · offline evaluation.

**Non-functional**
| NFR | How |
|---|---|
| Correct money | integer cents, deterministic rules, exact-match eval gate |
| Explainable | clause citations, fraud reasons, per-node audit log |
| Safe / compliant | PII redaction first, plan-filtered retrieval, output guardrail, human-in-the-loop |
| Observable | OpenTelemetry span per graph node, one trace per claim |
| Resilient | LLM optional; any LLM failure degrades to a template |
| Reproducible | seeded ML model, hashing embedder, golden set, multi-run consistency |
| Interoperable | REST for apps, MCP for AI agents |

## 3. Context

```mermaid
flowchart LR
    portal["Provider portal / clearinghouse"] -- REST --> CP["ClaimPilot"]
    adjuster["👩‍⚖️ Human adjuster"] -- "review approve/deny" --> CP
    agent["🤖 Other AI agents<br/>(Claude Desktop, IDE agents)"] -- MCP --> CP
    CP -- "OTLP traces" --> obs["Jaeger / Tempo / Datadog"]
    CP -. "optional letter" .-> llm["Claude API"]
```

## 4. Containers / components

```mermaid
flowchart TB
    api["FastAPI REST"] --> svc["ClaimService"]
    mcp["MCP server (stdio)"] --> svc
    mcp --> tools["search_policy · lookup_cpt · estimate_claim"]
    svc --> graph["LangGraph state machine<br/>+ checkpointer"]
    graph --> g1["guard_input<br/>(PII redaction)"]
    graph --> g2["adjudicate<br/>(rules, cents)"]
    graph --> g3["retrieve_policy<br/>(hybrid RAG + corrective loop)"]
    graph --> g4["score_fraud<br/>(rules + IsolationForest)"]
    graph --> g5["human_review<br/>(interrupt ⏸)"]
    graph --> g6["finalize<br/>(decision + guarded letter)"]
    g3 --> idx["HybridIndex<br/>BM25 + vectors + RRF"]
    idx --> kb[("Policy docs<br/>gold · silver · SIU")]
    graph -. spans .-> otel["OpenTelemetry"]
```

## 5. Main flow (risky claim)

```mermaid
sequenceDiagram
    autonumber
    participant P as Provider
    participant A as API
    participant G as LangGraph
    participant H as Adjuster
    P->>A: POST /v1/claims
    A->>G: invoke(thread_id=claim_id)
    G->>G: guard_input → adjudicate → retrieve_policy (retry if clause missing) → score_fraud
    G->>G: route: risk ≥ 0.7 / > $5k / no prior auth → human_review
    G-->>A: interrupt ⏸ (state checkpointed)
    A-->>P: 201 {status: pending_human_review, reasons, citations}
    H->>A: POST /v1/claims/{id}/review {approve}
    A->>G: invoke(Command(resume=...), thread_id=claim_id)
    G->>G: human_review re-runs, interrupt() returns answer → finalize
    A-->>H: {status: approved, payable_cents, explanation, audit}
```

## 6. Scaling path
| Stage | Change | Why |
|---|---|---|
| v1 (repo) | one process, InMemorySaver, in-memory index | zero infra, perfect for demo/tests |
| v2 | **PostgresSaver** checkpointer | paused claims survive restarts; many API replicas share state |
| v3 | pgvector / Qdrant + real embedding model; policy docs versioned by effective date | thousands of documents; "which policy version applied on service date?" |
| v4 | Kafka/SQS intake; workers per node type; batch fraud model retraining with drift monitoring | millions of claims/day |
| v5 | Review queue UI with SLA timers, 4-eyes approval above a threshold | operations at scale; separation of duties |

## 7. Failure modes
| Failure | Mitigation |
|---|---|
| LLM down / refuses / hallucinates | template fallback; output guardrail rejects wrong amounts / clauses |
| Retrieval misses the governing clause | corrective loop rewrites the query; eval measures recall |
| Wrong plan's clause cited | metadata filter BEFORE ranking |
| Process restart while claim is paused | v1 loses it (documented); v2 Postgres checkpointer |
| Fraud model drifts | features + reasons logged; PSI drift checks (see playbook) |
| PII leaks into logs/traces | redaction is the FIRST node; only redacted notes stored downstream |
