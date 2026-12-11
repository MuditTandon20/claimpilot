"""Member-facing explanation letter: template by default, optional Claude.

The LLM only *writes prose* from facts the deterministic engine produced; it never
decides money. Its output passes an output guardrail; on any violation (or API
error / refusal) we fall back to the template. "Graceful degradation": the claim
pipeline must never depend on an LLM being up.
"""

import logging
import os

from claimpilot import telemetry as T
from claimpilot.guardrails import check_explanation

log = logging.getLogger("claimpilot.explain")


def template_explanation(decision: str, lines: list[dict], payable_cents: int) -> str:
    parts = [f"Your claim was {decision.replace('_', ' ')}. Total payable: ${payable_cents / 100:,.2f}."]
    for lo in lines:
        cite = f" (policy {lo['clause']})" if lo.get("clause") else ""
        parts.append(f"- CPT {lo['cpt']}: {lo['status']} — {lo['reason']}{cite}.")
    return "\n".join(parts)


def _claude_explanation(facts: str) -> str | None:
    try:
        import anthropic
    except ImportError:
        return None
    client = anthropic.Anthropic()  # resolves ANTHROPIC_API_KEY / `ant auth login`
    model = "claude-opus-5-5"
    with T.span("chat " + model, **{T.OP: "chat", T.PROVIDER: "anthropic", T.MODEL: model}) as s:
        resp = client.beta.messages.create(
            model=model,
            max_tokens=1024,
            output_config={"effort": "low"},  # short, routine writing task
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",  # on a policy refusal, the API retries on a fallback model
            system="You write short, plain-English insurance claim letters. Use ONLY the facts given. "
                   "Never invent amounts or policy clauses.",
            messages=[{"role": "user", "content": facts}],
        )
        s.set_attribute(T.IN_TOK, resp.usage.input_tokens)
        s.set_attribute(T.OUT_TOK, resp.usage.output_tokens)
    if resp.stop_reason == "refusal":
        return None
    return "".join(b.text for b in resp.content if b.type == "text")


def explain(decision: str, lines: list[dict], payable_cents: int, allowed_clauses: set[str]) -> tuple[str, str]:
    """Returns (text, source) where source is 'template' or 'llm'."""
    template = template_explanation(decision, lines, payable_cents)
    if os.environ.get("CLAIMPILOT_LLM") != "anthropic":
        return template, "template"
    try:
        text = _claude_explanation("Rewrite this claim decision as a friendly letter:\n" + template)
    except Exception:  # network, auth, rate limit... never fail the claim over prose
        log.exception("LLM explanation failed; using template")
        return template, "template"
    if not text:
        return template, "template"
    violations = check_explanation(text, payable_cents, allowed_clauses)
    if violations:
        log.warning("LLM explanation rejected by guardrail: %s", violations)
        return template, "template"
    return text, "llm"
