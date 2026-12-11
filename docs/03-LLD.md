# 03 — Low-Level Design

## 1. Modules
```
src/claimpilot/
├── domain.py        # Claim/LineItem models, CPT table, plan BENEFITS (machine-readable policy)
├── adjudication.py  # PURE: claim -> per-line allowed/payable cents + clauses
├── rag.py           # tokenizer, clause chunker, HashingEmbedder, BM25, RRF, HybridIndex
├── guardrails.py    # PII redaction (+Luhn), output grounding check
├── fraud.py         # features, rules F-1..F-3, IsolationForest, FraudScore
├── explain.py       # template letter, optional Claude letter, guarded fallback
├── telemetry.py     # OTel provider, gen_ai.* attribute names, span() helper
├── agent.py         # LangGraph StateGraph, ClaimService (submit / review / status)
├── api.py           # FastAPI REST
├── mcp_server.py    # MCP tools (MCPServer, SDK 2.x)
├── evals.py         # golden-set harness + CI gates
└── data/policies/*.md, data/golden/claims.json
```
Dependency rule: `api / mcp_server → agent → (adjudication, rag, fraud, guardrails, explain) → domain`.
The pure core never imports FastAPI, LangGraph or MCP.

## 2. Graph state (`ClaimState`)
| Key | Written by | Notes |
|---|---|---|
| `claim` | input | notes already redacted at the service boundary |
| `pii_found` | input + guard_input | counts by type, never the values |
| `adjudication` | adjudicate | lines, payable_cents, needs_prior_auth, clauses |
| `retrieval`, `retrieval_attempts` | retrieve_policy | evidence + how many tries |
| `fraud` | score_fraud | risk, ml_anomaly, reasons, features |
| `review` | human_review | `{action, reviewer, note}` from `Command(resume=…)` |
| `decision`, `payable_cents`, `explanation*` | finalize | |
| `audit` | every node | `Annotated[list, operator.add]` reducer → append, not overwrite |

## 3. Graph

```mermaid
stateDiagram-v2
    [*] --> guard_input
    guard_input --> adjudicate
    adjudicate --> retrieve_policy
    retrieve_policy --> retrieve_policy: clause missing & attempts < 2 (inside node loop)
    retrieve_policy --> score_fraud
    score_fraud --> human_review: review_reasons(state) non-empty
    score_fraud --> finalize: otherwise
    human_review --> finalize: resume(approve|deny)
    finalize --> [*]
```

## 4. Algorithms

### 4.1 Adjudication per line (integer cents)
```
if lag_days > filing_limit:            deny ALL lines (clause *-7)
for line:
  unknown CPT        -> denied
  excluded category  -> denied (clause *-6)
  duplicate w/o modifier -> denied (F-2)
  needs prior auth & none -> pended (clause *-4)  ⇒ needs_prior_auth = True
  allowed = min(billed, typical[cpt], plan_cap[category])
  payable = int(allowed × coinsurance + 0.5)       # round half-up once, at the end
```

### 4.2 Hybrid retrieval
```
candidates = chunks where doc ∈ {member_plan, fraud_guidelines}     # filter first
bm25_rank  = top-10 by BM25(query)   (k1=1.5, b=0.75)
dense_rank = top-10 by cosine(embed(query), embed(chunk))
score(d)   = Σ 1/(60 + rank)        # Reciprocal Rank Fusion
```

### 4.3 Corrective retrieval loop
```
needed = clauses the adjudicator used
repeat ≤ 2:
  hits = search(query, k = max(3, |needed|))
  missing = needed − clauses(hits)
  if not missing: break
  query = "clause X clause Y " + codes        # rewrite toward the gap
```

### 4.4 Fraud risk
```
rule_risk = 0.35·upcoding + 0.40·[duplicates>0] + 0.40·[max_charge_ratio>3]
ml        = sigmoid(−12 · IsolationForest.decision_function(features))
risk      = min(1, rule_risk + 0.3·ml)
human review if risk ≥ 0.7 or total > $5,000 or prior auth missing   (F-4)
```

### 4.5 Human-in-the-loop
`interrupt(payload)` saves state and returns control to the caller with
`snapshot.next == ("human_review",)`. `invoke(Command(resume=answer), thread_id)`
**re-executes the node from the top**; `interrupt()` now returns `answer`.
⇒ code before `interrupt()` must be idempotent (no emails, no payments).

## 5. API contract
| Method | Path | Success | Errors |
|---|---|---|---|
| POST | `/v1/claims` | 201 decision or `pending_human_review` | 409 duplicate claim_id, 422 invalid |
| GET | `/v1/claims/{id}` | 200 status, lines, citations, fraud, audit | 404 |
| POST | `/v1/claims/{id}/review` | 200 final decision | 404, 409 not awaiting review, 422 bad action |
| GET | `/healthz` | 200 | |

## 6. MCP tools
| Tool | Side effects | Purpose |
|---|---|---|
| `search_policy(query, plan, k)` | none (query redacted) | cite clauses |
| `lookup_cpt(cpt)` | none | code reference |
| `estimate_claim(claim)` | none | dry run: payout + fraud |
| `submit_claim(claim)` | stores state | full pipeline |

Read-only tools are separated from the state-changing one so a host can auto-approve
reads and ask the human before `submit_claim`.

## 7. Telemetry
One trace per claim: root `invoke_agent claimpilot` → child `node <name>` per node.
Attributes: `gen_ai.operation.name`, `gen_ai.agent.name`, `gen_ai.tool.name`,
`claimpilot.claim_id`; LLM spans add `gen_ai.provider.name`, `gen_ai.request.model`,
`gen_ai.usage.input_tokens/output_tokens`. Exceptions recorded + span status ERROR.
