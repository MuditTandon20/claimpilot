# ClaimPilot 🩺💳🛡️ — agentic insurance-claims copilot

**Healthcare × Insurance × FinTech.** A LangGraph agent that adjudicates medical claims to the
cent, cites the exact policy clause, scores fraud with reasons, pauses risky claims for a
human, and traces every step with OpenTelemetry — exposed over REST **and** MCP.

> Design principle: **LLMs assist, rules decide money, humans own risky calls.**

```
POST /v1/claims  (99215 + routine cold diagnosis, $900, MRI without prior auth)
→ pending_human_review
  reasons:   F-4 fraud risk 0.998 >= 0.7 · F-4 prior authorization missing
  fraud:     F-1 possible upcoding · F-3 charge 4.1x typical · ML anomaly 0.83
  citations: S-2 Office visits · S-4 Advanced imaging
POST /v1/claims/{id}/review {"action":"approve","reviewer":"alice"}
→ partially_approved, payable $154.00, full audit trail
```

## What's inside
| Capability | Tech |
|---|---|
| Agent orchestration, loops, human-in-the-loop, checkpoints | **LangGraph 1.x** (`interrupt`, `Command`, `InMemorySaver`) |
| Hybrid RAG with citations + corrective retry | BM25 + vector embeddings + Reciprocal Rank Fusion |
| Exact payouts | deterministic rules, integer cents |
| Fraud, waste & abuse | explainable rules + scikit-learn **IsolationForest** |
| PHI/PII protection | boundary redaction (regex + Luhn), output grounding guardrail |
| Observability | **OpenTelemetry** spans with GenAI semantic conventions |
| Agent interoperability | **MCP** server (Python SDK 2.x `MCPServer`) |
| Optional LLM letter | Claude via official SDK, refusal fallback, template degradation |
| Quality gate | golden-set eval: decision, exact payout, retrieval recall, multi-run consistency |

## Quick start (offline, no API keys)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest
```
```powershell
claimpilot-eval
```
```powershell
uvicorn claimpilot.api:create_app --factory --reload
```
Open http://localhost:8000/docs. See traces in the console:
```powershell
$env:CLAIMPILOT_TRACE_CONSOLE = "1"
```

### Use it from an AI agent (MCP)
Add to your MCP client config (e.g. Claude Desktop):
```json
{"mcpServers": {"claimpilot": {"command": "C:/path/to/claimpilot/.venv/Scripts/claimpilot-mcp.exe"}}}
```

### Optional: LLM-written member letters
```powershell
pip install -e ".[llm]"
```
```powershell
$env:CLAIMPILOT_LLM = "anthropic"
```
Then authenticate with `ant auth login` (or set `ANTHROPIC_API_KEY`).

## Docs — read in order
| # | Doc | |
|---|---|---|
| 01 | [Research](docs/01-RESEARCH.md) | market + arXiv findings behind every choice (with sources) |
| 02 | [HLD](docs/02-HLD.md) | requirements, diagrams, flow, scaling path, failure modes |
| 03 | [LLD](docs/03-LLD.md) | modules, state, algorithms, API & MCP contracts, telemetry |
| 04 | [Decisions](docs/04-DECISIONS.md) | 12 ADRs with alternatives and trade-offs |
| 05 | [Tools explained](docs/05-TOOLS-EXPLAINED.md) | every technology in plain language + interview Q&A |
| 06 | [Debugging playbook](docs/06-DEBUGGING-PLAYBOOK.md) | 14 "if this breaks, debug it like this" scenarios (2 real) |
| 07 | [Interview prep](docs/07-INTERVIEW-PREP.md) | pitch, whiteboard, 16 Q&As, résumé bullets |

## Status
41 tests · 95% coverage · eval gates 100% · lint clean. Synthetic policies and claims —
not real medical or insurance advice.

## License
MIT
