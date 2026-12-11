import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from claimpilot import telemetry
from claimpilot.agent import ClaimService
from claimpilot.domain import Claim
from claimpilot.rag import HybridIndex

_EXPORTER = InMemorySpanExporter()
telemetry.add_exporter(_EXPORTER)


@pytest.fixture(scope="session")
def index() -> HybridIndex:
    return HybridIndex.from_package_data()


@pytest.fixture
def service(index) -> ClaimService:
    return ClaimService(index)  # fresh in-memory checkpointer per test


@pytest.fixture
def spans():
    _EXPORTER.clear()
    return _EXPORTER


def make_claim(**overrides) -> Claim:
    base = dict(claim_id="t1", member_id="m1", plan="gold", provider_id="p1",
                service_date="2026-11-01", submitted_date="2026-11-05", diagnosis_codes=["M54.5"],
                line_items=[{"cpt": "99214", "billed_cents": 15000}])
    base.update(overrides)
    return Claim.model_validate(base)
