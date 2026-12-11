# 05 — Every tool & concept, explained simply

For each: **What** (one line) · **Analogy** · **In this project** · **Interview Q → answer**.

---

## LangGraph
**What:** a library for building LLM apps/agents as a *graph of steps* with shared state.
**Analogy:** a flowchart where every box is a Python function and the arrows can branch, loop, or pause for a human.
**Here:** `agent.py` → 6 nodes, a conditional edge (`route`), a loop (corrective retrieval), an `interrupt` (human review), a checkpointer (pause/resume).
**Key ideas:** `StateGraph(State)`, `add_node`, `add_edge`, `add_conditional_edges`, reducers (`Annotated[list, operator.add]`), `interrupt()`, `Command(resume=...)`, `thread_id`.
**Q:** *Why not just a while-loop calling the LLM with tools?* → **A:** control + auditability + persistence. A graph makes the allowed paths explicit, survives restarts via checkpoints, and lets a human pause any step.

## Checkpointer (InMemorySaver / PostgresSaver)
**What:** saves graph state after every step under a `thread_id`.
**Analogy:** auto-save in a video game.
**Here:** each claim is a thread; a paused claim resumes exactly at `human_review`.
**Q:** *What happens to paused claims if the server restarts?* → **A:** with InMemorySaver they're lost — that's why prod uses PostgresSaver.

## RAG (Retrieval-Augmented Generation)
**What:** fetch relevant documents first, then answer/decide using them.
**Analogy:** open-book exam instead of answering from memory.
**Here:** we retrieve the policy clause that justifies each line decision and cite it.

## BM25
**What:** classic keyword ranking (TF-IDF family) with length normalisation.
**Analogy:** Ctrl+F that knows rare words matter more.
**Here:** finds exact codes like `70551`.  **Formula intuition:** more matches of rare terms ↑, very long documents ↓ (parameter `b`), repeated term gives diminishing returns (`k1`).

## Embeddings / dense retrieval
**What:** turn text into vectors so similar meaning → nearby vectors (cosine similarity).
**Analogy:** placing sentences on a map; "back MRI" lands near "lumbar spine MRI".
**Here:** `HashingEmbedder` (offline stand-in). Production: a sentence-transformer or an embedding API, stored in pgvector/Qdrant.

## Reciprocal Rank Fusion (RRF)
**What:** merge rankings: `Σ 1/(60 + rank)`.
**Analogy:** two judges each rank contestants; you combine positions, not raw scores.
**Q:** *Why not average the scores?* → **A:** BM25 and cosine live on different scales; RRF needs only ranks.

## Corrective RAG (CRAG)
**What:** grade retrieved evidence; if insufficient, rewrite the query and retrieve again.
**Here:** grader = "are all clauses the adjudicator used present?" → deterministic, testable.

## Guardrails
**What:** checks on inputs and outputs of AI systems.
**Here:** input = PII redaction (regex + Luhn); output = no over-promising amounts, no un-retrieved clause citations.
**Q:** *Regex vs ML for PII?* → **A:** both: regex is precise & fast for structured PII (SSN, cards); NER catches names/addresses. Layer them.

## Luhn checksum
**What:** the check-digit algorithm on credit cards.
**Here:** avoids redacting random 16-digit ids that aren't cards (fewer false positives).

## IsolationForest
**What:** unsupervised anomaly detector; anomalies get isolated with fewer random splits.
**Analogy:** in a crowd, the person in a bright costume is found in 2 questions; average people need 10.
**Here:** `fraud.py` scores how unusual a claim is versus normal traffic.
**Q:** *Why unsupervised?* → **A:** confirmed fraud labels are scarce, late and biased.

## Integer cents
**What:** store money as whole minor units.  **Q:** *Why?* → `0.1 + 0.2 = 0.30000000000000004` in floats.

## OpenTelemetry (OTel)
**What:** open standard for traces, metrics, logs.
**Concepts:** *trace* = one request's journey; *span* = one timed step; *attributes* = key/values; *exporter* = where spans go (console, OTLP → Jaeger/Tempo/Datadog).
**Here:** one trace per claim, one span per node, `gen_ai.*` attributes.
**Q:** *Simple vs Batch span processor?* → Simple exports synchronously (tests); Batch buffers and exports in the background (production).

## GenAI semantic conventions
**What:** standard attribute names for AI telemetry (`gen_ai.operation.name`, `gen_ai.usage.input_tokens`…). Experimental in 2026 → pin & centralise names.

## MCP (Model Context Protocol)
**What:** open protocol (JSON-RPC) for exposing tools/resources/prompts to AI agents.
**Analogy:** USB-C for AI tools — one plug, many devices.
**Transports:** stdio (local, spawned by the client) and Streamable HTTP (remote).
**Here:** `mcp_server.py` exposes 4 tools; SDK 2.x class is `MCPServer`.
**Q:** *MCP vs a REST API?* → REST is for programs you write; MCP is self-describing (tool names, JSON schemas, descriptions) so an LLM can discover and call tools without custom glue.

## FastAPI + Pydantic
**What:** typed Python web framework; Pydantic validates input at the edge (422 on bad data).
**Here:** `Claim` model validates CPT format, positive amounts, date order.

## Evaluation harness
**What:** fixed dataset + metrics + thresholds, run in CI.
**Here:** decision accuracy, exact payout, retrieval recall, multi-run consistency.
**Q:** *How do you evaluate an agent?* → outcome metrics + process metrics (did it retrieve the right evidence, take the right route?) + multi-run variance + regression gating.

## Claude API (optional letter)
**What:** LLM API. Here: official `anthropic` SDK, model `claude-opus-5-5`, `effort: low` for a routine writing task, server-side refusal fallback enabled, `stop_reason == "refusal"` handled, output guard-railed, template fallback.
