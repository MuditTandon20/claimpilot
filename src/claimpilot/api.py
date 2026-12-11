"""REST API (FastAPI).

POST /v1/claims                 submit; returns decision or pending_human_review
GET  /v1/claims/{id}            status, citations, fraud reasons, audit trail
POST /v1/claims/{id}/review     human adjuster approves/denies a paused claim
GET  /healthz

Note the API is synchronous on purpose: adjudication is CPU-light and takes
milliseconds (no LLM on the critical path). If the LLM letter were mandatory,
we'd switch to the 202-Accepted + poll pattern used in EvalForge.
"""

from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from claimpilot import __version__
from claimpilot.agent import ClaimService
from claimpilot.domain import Claim


class ReviewIn(BaseModel):
    action: Literal["approve", "deny"]
    reviewer: str = Field(min_length=1)
    note: str = ""


def create_app(service: ClaimService | None = None) -> FastAPI:
    app = FastAPI(title="ClaimPilot", version=__version__,
                  description="Agentic insurance-claims copilot: Healthcare x Insurance x FinTech")
    svc = service or ClaimService()

    @app.get("/healthz")
    def healthz():
        return {"status": "ok", "version": __version__}

    @app.post("/v1/claims", status_code=201)
    def submit(claim: Claim):
        try:
            svc.status(claim.claim_id)
            raise HTTPException(409, "claim_id already submitted")  # idempotency on natural key
        except KeyError:
            pass
        return svc.submit(claim)

    @app.get("/v1/claims/{claim_id}")
    def get_claim(claim_id: str):
        try:
            return svc.status(claim_id)
        except KeyError:
            raise HTTPException(404, "claim not found") from None

    @app.post("/v1/claims/{claim_id}/review")
    def review(claim_id: str, body: ReviewIn):
        try:
            return svc.review(claim_id, body.action, body.reviewer, body.note)
        except KeyError:
            raise HTTPException(404, "claim not found") from None
        except LookupError as e:
            raise HTTPException(409, str(e)) from None

    return app
