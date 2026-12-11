# 06 — Debugging Playbook: "if THIS happens, debug it like THIS"

Each scenario: **Symptom → Hypotheses → How to investigate (commands/code) → Fix → Prevent**.
#1 and #2 really happened while building this project.

---

## 1. PII found in stored state even though we "redact first" ✅ real bug
**Symptom:** an auditor dumps the checkpoint store and finds an SSN.
**Hypotheses:** (a) redaction regex missed a format; (b) data was persisted *before* the
redaction ran; (c) redaction ran but the raw copy was never removed from state.
**Investigate** (reproduced on the old code path):
```python
for snap in service.graph.get_state_history({"configurable": {"thread_id": "raw"}}):
    print("step", snap.metadata.get("step"), "raw SSN stored:", "123-45-6789" in str(snap.values))
```
```
step 5 … step 0  raw SSN stored: True
step -1          raw SSN stored: False
```
So it was NOT (b) — my first guess was wrong. Steps 0–5 all contained it → **(c)**: the guard
node wrote the clean text to a *new* key (`redacted_notes`) and left `claim.notes` untouched,
and every later checkpoint copied the full state forward.
**Fix:** redact at the service boundary before `graph.invoke` (`ClaimService.submit`), so the
raw text never enters graph state at all; the guard node stays as a second check.
**Prevent:** regression test `test_raw_pii_never_reaches_the_checkpoint_store` scans *every* checkpoint.
**Lessons:** (1) "sanitised copy next to the original" is not sanitised; (2) checkpointing
persists the *whole* state at every step, so anything in state is stored N times;
(3) verify your root-cause story with evidence — the obvious hypothesis was wrong.

## 2. Test fails: expected payable 14400, got 13500 ✅ real
**Hypotheses:** code bug vs **wrong expected value (test oracle)**.
**Investigate:** compute by hand: `min(billed 15000, typical 16000) = 15000 × 0.90 = 13500`.
**Fix:** the test was wrong. **Lesson:** a red test means "code and spec disagree" — check both.

## 3. A claim is auto-approved but should have gone to human review
**Investigate:** `GET /v1/claims/{id}` → read `fraud.risk`, `fraud.features`, `audit`.
Then call the pure function directly:
```python
from claimpilot.agent import review_reasons; review_reasons(state)
```
**Common causes:** threshold off-by-one (`>` vs `>=`), feature bug (e.g. duplicate counting ignores modifiers), model drift lowering anomaly scores.
**Prevent:** boundary tests at exactly 0.7 and exactly $5,000; add the claim to the golden set.

## 4. Wrong policy clause cited (or a SILVER member gets a GOLD clause)
**Investigate:** run the search alone and print ranks from each retriever:
```python
for h in index.search(query, k=5, docs={"silver_plan","fraud_guidelines"}):
    print(h.chunk.id, h.score, "bm25 rank", h.bm25_rank, "dense rank", h.dense_rank)
```
**Causes:** missing metadata filter; query lacks the code; chunk boundaries merged two clauses; embedding model doesn't know medical terms.
**Fix:** filter before ranking; add codes to the query; clause-level chunking; domain embedding model.
**Metric to watch:** `retrieval_recall` in `claimpilot-eval`.

## 5. Corrective retrieval loops forever / is slow
**Cause:** no max-attempts cap or a grader that can never be satisfied.
**Fix:** `MAX_RETRIEVAL_ATTEMPTS`; log `attempt n got=… missing=…` (already in `audit`).

## 6. Human review resume does something twice (e.g. sends two emails)
**Cause:** LangGraph **re-runs the interrupted node from the top** on resume.
**Fix:** keep code before `interrupt()` side-effect free; move side effects to a later node or make them idempotent (idempotency key per claim).

## 7. "My router set `state['x']` and it disappeared"
**Cause:** routing functions' mutations are not persisted; only node *return values* update state.
**Fix:** compute in a node, or make routing a pure function (`review_reasons`).

## 8. Parallel nodes overwrite each other's list
**Cause:** state key without a reducer → last write wins.
**Fix:** `Annotated[list[str], operator.add]` (we use it for `audit`).

## 9. LLM letter says "$500" when payout is $216
**Defense:** `check_explanation` rejects it → template is sent; warning logged.
**Investigate:** trace span `chat claude-opus-5-5` (tokens, latency) + log line with violations.
**Fix:** tighten system prompt; give the model ONLY the computed facts; keep the guardrail.

## 10. LLM API errors: 429 / 529 / timeouts / `stop_reason: refusal`
**Behaviour:** caught → template letter (claim still decided). For refusals the API's
server-side fallback may answer with another model; if the final `stop_reason` is still
`refusal` we fall back to the template.
**Prevent:** never put an LLM on the critical path of a money decision.

## 11. Fraud alerts suddenly spike (or drop to zero) after a release / new month
**Hypotheses:** data drift (new provider mix, price inflation), feature pipeline bug, model version changed.
**Investigate:** compare feature distributions this week vs training data — Population Stability Index:
```
PSI = Σ (actual% − expected%) · ln(actual% / expected%)   per bucket
< 0.1 stable · 0.1–0.25 watch · > 0.25 retrain/investigate
```
Check `max_charge_ratio` first: if typical prices in `CPT_TABLE` are stale, everything looks inflated.
**Fix:** refresh reference prices; retrain on recent paid claims; version models and record the version in each span.

## 12. Traces missing in Jaeger/Datadog
**Checklist:** exporter configured? (`CLAIMPILOT_TRACE_CONSOLE=1` prints spans locally) · using BatchSpanProcessor and the process exited before flush → call `provider.shutdown()` · spans created on a different TracerProvider than the one with the exporter · sampling ratio 0.

## 13. MCP client says "no tools" / can't connect
**Checklist:** run `python -m claimpilot.mcp_server` manually — any stack trace? · **print() to stdout corrupts the stdio JSON-RPC stream** (log to stderr) · client config points to the venv's python · SDK version mismatch (`FastMCP` import error ⇒ you're on SDK 2.x: use `MCPServer`).

## 14. "Works locally, different decision in CI"
**Causes:** unseeded randomness, dict/set ordering in output, timezone/date (`date.today()`), different library versions.
**Fix:** seeds (`random_state=42`), sort outputs, inject dates, pin dependencies; `consistency` eval metric catches it.

## General debugging method (say this in interviews)
1. **Reproduce** with the smallest input (turn it into a test).
2. **Observe** — traces, audit log, state history; don't guess.
3. **Hypothesise** 2–3 causes; **bisect** with pure functions called directly.
4. **Fix** the root cause, not the symptom.
5. **Prevent** — regression test + golden case + alert/metric.
