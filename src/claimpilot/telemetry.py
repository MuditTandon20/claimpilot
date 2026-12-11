"""OpenTelemetry tracing with GenAI semantic-convention attributes.

WHY OpenTelemetry: vendor-neutral. The same spans go to Jaeger, Grafana Tempo,
Datadog, Honeycomb or Langfuse by swapping an exporter — no code changes.

WHY GenAI semantic conventions (gen_ai.*): standard attribute names mean
any observability backend can render "agent -> tool -> LLM call" trees.
NOTE (Dec 2026): the GenAI/MCP conventions are still *experimental* and moved to
the separate `semantic-conventions-genai` repo; pin the names you emit and expect
renames. We keep all attribute names in this one module so a rename is a one-line fix.
"""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SimpleSpanProcessor, SpanExporter
from opentelemetry.trace import Status, StatusCode

# Attribute names (single source of truth)
OP = "gen_ai.operation.name"
AGENT = "gen_ai.agent.name"
TOOL = "gen_ai.tool.name"
PROVIDER = "gen_ai.provider.name"
MODEL = "gen_ai.request.model"
IN_TOK = "gen_ai.usage.input_tokens"
OUT_TOK = "gen_ai.usage.output_tokens"

_provider = TracerProvider(resource=Resource.create({"service.name": "claimpilot"}))
if os.environ.get("CLAIMPILOT_TRACE_CONSOLE") == "1":
    _provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
tracer = _provider.get_tracer("claimpilot")


def add_exporter(exporter: SpanExporter) -> None:
    """Tests attach an InMemorySpanExporter; prod would add an OTLP exporter
    (BatchSpanProcessor, not Simple — batching keeps export off the hot path)."""
    _provider.add_span_processor(SimpleSpanProcessor(exporter))


@contextmanager
def span(name: str, **attrs: Any) -> Iterator[Any]:
    with tracer.start_as_current_span(name) as s:
        for k, v in attrs.items():
            if v is not None:
                s.set_attribute(k, v)
        try:
            yield s
        except Exception as e:
            s.record_exception(e)
            s.set_status(Status(StatusCode.ERROR, str(e)))
            raise
