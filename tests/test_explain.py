"""The LLM path is tested with a fake, never a real API: offline, free, deterministic."""

from claimpilot import explain as E

LINES = [{"cpt": "99214", "status": "paid", "reason": "covered at 90%", "clause": "G-2"}]


def test_template_is_default(monkeypatch):
    monkeypatch.delenv("CLAIMPILOT_LLM", raising=False)
    text, source = E.explain("approved", LINES, 13500, {"G-2"})
    assert source == "template" and "$135.00" in text and "G-2" in text


def test_llm_output_used_when_it_passes_guardrail(monkeypatch):
    monkeypatch.setenv("CLAIMPILOT_LLM", "anthropic")
    monkeypatch.setattr(E, "_claude_explanation", lambda facts: "Good news! We pay $135.00 under G-2.")
    assert E.explain("approved", LINES, 13500, {"G-2"}) == ("Good news! We pay $135.00 under G-2.", "llm")


def test_hallucinating_llm_falls_back_to_template(monkeypatch):
    monkeypatch.setenv("CLAIMPILOT_LLM", "anthropic")
    monkeypatch.setattr(E, "_claude_explanation", lambda facts: "We pay $9,999.00 per clause G-9!")
    assert E.explain("approved", LINES, 13500, {"G-2"})[1] == "template"


def test_llm_outage_or_refusal_degrades_gracefully(monkeypatch):
    monkeypatch.setenv("CLAIMPILOT_LLM", "anthropic")

    def boom(facts):
        raise TimeoutError("api down")

    monkeypatch.setattr(E, "_claude_explanation", boom)
    assert E.explain("approved", LINES, 13500, {"G-2"})[1] == "template"
    monkeypatch.setattr(E, "_claude_explanation", lambda facts: None)  # refusal
    assert E.explain("approved", LINES, 13500, {"G-2"})[1] == "template"
