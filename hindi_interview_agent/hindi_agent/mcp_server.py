"""Optional read-only MCP evidence server. It never exposes candidate sessions."""

import argparse
from .retrieval import ConceptEncoder, Retriever, resolve_versions
from .store import Store
from datetime import date


def build_server(policy_path):
    from mcp.server.fastmcp import FastMCP

    server = FastMCP("Hindi Interview Evidence")
    evidence = Store(policy_path, readonly=True)
    retriever = Retriever(evidence, ConceptEncoder())

    @server.tool()
    def search_evidence(query: str, scheme: str, jurisdiction: str) -> dict:
        """Find up to three approved facts using the offline fixture index."""
        if len(query) > 6000:
            return {"error": "Query too long"}
        return {"encoder": retriever.encoder.name, "results": retriever.search(query, scheme, jurisdiction)}

    @server.tool()
    def get_fact(fact_id: str) -> dict:
        """Read an approved policy fact with its original passage and page."""
        for fact in evidence.facts():
            if fact.id == fact_id:
                return fact.record()
        return {"error": "Fact not found"}

    @server.tool()
    def resolve_rule(rule: str, scheme: str, jurisdiction: str, as_of: str) -> dict:
        """Resolve the complete approved history of a rule for a reference date."""
        try:
            fact, old, reason = resolve_versions(evidence.facts(scheme, jurisdiction), rule, date.fromisoformat(as_of))
            return {"current": fact.record() if fact else None, "superseded": [f.record() for f in old],
                    "review_reason": reason}
        except ValueError:
            return {"error": "Use an ISO date"}

    @server.tool()
    def get_branches(plan_id: str) -> dict:
        """Inspect question-preparation branch states, containing no candidate responses."""
        return {"branches": evidence.branches(plan_id)}

    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-db", default="runs/state/policy.db")
    args = parser.parse_args()
    build_server(args.policy_db).run(transport="stdio")


if __name__ == "__main__":
    main()
