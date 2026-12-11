# 01 — Research: why THIS project, why THESE technologies (Dec 2026)

Before writing code we checked what the market pays for and what research is
pointing at. Treat salary numbers as directional — most come from career sites and
recruiter reports, not audited payroll data.

## What the job market rewards
| Signal | Finding | Source |
|---|---|---|
| Top-paid skill area | AI engineering is reported as the highest-paying IT skill; agentic AI engineering and MLOps/LLMOps are among the best-paid skills | [CIO.com](https://www.cio.com/article/4258425/15-hottest-ai-skills-for-higher-pay.html) |
| Agentic AI engineer pay (US) | ~$195K median base; demand reported up 280% YoY | [InfotechLead](https://infotechlead.com/artificial-intelligence/highest-paying-ai-skills-in-2026-agentic-ai-llm-engineering-and-ai-architecture-lead-salary-race-98430) |
| Salary band | $185K–$320K base for agent engineers | [Presenc.ai](https://presenc.ai/research/agent-engineer-career-guide-2026) |
| Framework demand | **LangGraph** is the most frequently cited agent framework in listings | [Presenc.ai](https://presenc.ai/research/agent-engineer-career-guide-2026) |
| Premium skills | LLM deployment, MLOps infrastructure | [Salario.io](https://salario.io/blog/ai-engineer-salary/) |
| India market | AI/ML among highest-paying skills | [Naukri](https://www.naukri.com/blog/high-paying-skills-in-india/amp) |

**Takeaway:** "Agentic AI + production engineering (observability, evals, guardrails)" is
the sweet spot. Many candidates can build a demo agent; far fewer can make it **safe,
testable and observable**. ClaimPilot is built to show exactly that.

## What research says (arXiv)
| Paper | Idea we applied |
|---|---|
| [Agentic RAG survey (2501.09136)](https://arxiv.org/abs/2501.09136) | Enterprise agentic RAG needs **process-level** evaluation and governance, not only final-answer scores → our audit trail + retrieval-recall metric |
| [BADGER (2606.02109)](https://arxiv.org/pdf/2606.02109) | Enterprise agents need **domain guardrails** such as regulatory compliance checks → plan-filtered retrieval, money computed by rules, output guardrail |
| [Survey on evaluation of LLM agents (2503.16416)](https://arxiv.org/html/2503.16416v2) | Benchmarks under-test policy compliance; penalise non-compliant actions → golden set includes exclusions, late filing, prior auth |
| [Multi-run evaluation (2611.31266)](https://arxiv.org/pdf/2611.31266) | One run hides variability → our `consistency` metric runs every case N times |
| [Corrective agentic hybrid RAG (2607.24663)](https://arxiv.org/pdf/2607.24663) | Hybrid retrieval + a corrective loop → BM25 + vectors + RRF, with grade-and-retry |

## Industry standards adopted
* **Model Context Protocol (MCP)** — standard way to expose tools to any AI agent. Python SDK 2.x renamed `FastMCP` → `MCPServer` (we hit this live; most tutorials are outdated).
* **OpenTelemetry GenAI semantic conventions** — standard `gen_ai.*` span attributes. Still *experimental* and moved to a separate repo in 2026, so pin names ([OTel GenAI repo](https://github.com/open-telemetry/semantic-conventions-genai), [Dash0 explainer](https://www.dash0.com/knowledge/opentelemetry-genai-semantic-conventions-explained)).

## Why 3 industries
| Industry | What it contributes | Interview talking point |
|---|---|---|
| Healthcare | CPT/ICD-10 codes, PHI protection | "I redact PHI before any LLM, log or trace sees it" |
| Insurance | Plans, coinsurance, caps, exclusions, prior auth, filing limits | "Coverage logic is deterministic and cites the clause" |
| FinTech | Integer-cents money, fraud/anomaly scoring, audit trail | "LLMs assist, rules decide money; every decision is traceable" |

Claims processing is a real, multi-billion-dollar automation target, so this is a
credible domain, not a toy.
