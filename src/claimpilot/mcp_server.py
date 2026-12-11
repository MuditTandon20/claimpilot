"""MCP server: exposes ClaimPilot's capabilities as tools any AI agent can call
(Claude Desktop, Claude Code, IDE agents, your own LangGraph agent...).

MCP (Model Context Protocol) = "USB-C for AI tools": one standard JSON-RPC
interface instead of a custom integration per agent framework.

NOTE: MCP Python SDK 2.x renamed `FastMCP` -> `MCPServer`
(`from mcp.server import MCPServer`). Most tutorials online still show v1 code.

Run (stdio transport, what desktop clients spawn):   claimpilot-mcp
"""

from mcp.server import MCPServer

from claimpilot.adjudication import adjudicate
from claimpilot.agent import ClaimService
from claimpilot.domain import CPT_TABLE, Claim
from claimpilot.fraud import score_claim
from claimpilot.guardrails import redact
from claimpilot.rag import HybridIndex

server = MCPServer(
    name="claimpilot",
    instructions="Tools for insurance claim adjudication. Money decisions come from deterministic "
                 "rules; always cite the policy clauses returned by search_policy.",
)
_index = HybridIndex.from_package_data()
_service = ClaimService(_index)


@server.tool()
def search_policy(query: str, plan: str = "gold", k: int = 3) -> list[dict]:
    """Hybrid (BM25 + vector) search over plan documents and fraud guidelines.
    plan: 'gold' or 'silver'. Returns clause id, title and text for citation."""
    hits = _index.search(redact(query).text, k=k, docs={f"{plan}_plan", "fraud_guidelines"})
    return [{"clause": h.chunk.id, "title": h.chunk.title, "text": h.chunk.text} for h in hits]


@server.tool()
def lookup_cpt(cpt: str) -> dict:
    """Return name, category and typical allowed amount (USD) for a CPT code."""
    ref = CPT_TABLE.get(cpt)
    if ref is None:
        return {"cpt": cpt, "found": False}
    return {"cpt": cpt, "found": True, "name": ref["name"], "category": ref["category"],
            "typical_usd": ref["typical_cents"] / 100}


@server.tool()
def estimate_claim(claim: dict) -> dict:
    """Dry-run adjudication + fraud score for a claim (no state is stored)."""
    c = Claim.model_validate(claim)
    adj, fraud = adjudicate(c), score_claim(c)
    return {"payable_usd": adj.payable_cents / 100, "lines": [vars(lo) for lo in adj.lines],
            "fraud_risk": fraud.risk, "fraud_reasons": fraud.reasons}


@server.tool()
def submit_claim(claim: dict) -> dict:
    """Run the full agent pipeline; may return status 'pending_human_review'."""
    return _service.submit(Claim.model_validate(claim))


def main() -> None:  # pragma: no cover
    server.run("stdio")


if __name__ == "__main__":  # pragma: no cover
    main()
