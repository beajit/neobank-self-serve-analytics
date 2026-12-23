"""MCP server exposing the governed analytics layer as tools.

Run with:  nbagent mcp      (stdio transport, for Claude Desktop / any MCP client)

The client's own LLM does the reasoning; these tools give it schema discovery, governed metric
definitions and a guarded, read-only SQL executor. `ask_question` additionally exposes the full
agent for clients that want a single call.
"""

from __future__ import annotations

import sqlite3
from typing import Any

try:  # MCP Python SDK v2
    from mcp.server.mcpserver import MCPServer as _Server
except ImportError:  # pragma: no cover - SDK v1
    from mcp.server.fastmcp import FastMCP as _Server

from .config import get_settings
from .db import ReadOnlyDatabase
from .semantic import allowed_tables, get_metric, load_semantic_layer, schema_prompt
from .sql_guard import UnsafeSQLError, validate_sql

server = _Server(
    "neobank-analytics",
    instructions=(
        "Governed self-serve analytics over a synthetic neobank dataset. Always call "
        "get_metric_definition before computing a metric that exists in list_metrics, "
        "and reuse its SQL. run_sql is read-only."
    ),
)


def _db() -> ReadOnlyDatabase:
    s = get_settings()
    return ReadOnlyDatabase(s.db_path, s.query_timeout_s, s.max_rows)


@server.tool()
def describe_schema() -> str:
    """Return every table, its grain and column descriptions."""
    return schema_prompt()


@server.tool()
def list_metrics() -> list[dict[str, str]]:
    """List governed metrics (name, label, one-line description)."""
    return [
        {"name": m["name"], "label": m["label"], "description": m["description"].strip()}
        for m in load_semantic_layer()["metrics"]
    ]


@server.tool()
def get_metric_definition(name: str) -> dict[str, Any]:
    """Return the full definition and reference SQL for one governed metric."""
    metric = get_metric(name)
    if metric is None:
        return {"error": f"Unknown metric '{name}'. Call list_metrics."}
    return metric


@server.tool()
def run_sql(sql: str) -> dict[str, Any]:
    """Execute ONE read-only SELECT. Non-SELECT statements and unknown tables are rejected."""
    try:
        db = _db()
        safe = validate_sql(sql, allowed_tables(), db.max_rows)
        result = db.execute(safe)
    except UnsafeSQLError as e:
        return {"error": f"Rejected by SQL guard: {e}"}
    except sqlite3.Error as e:
        return {"error": f"SQL error: {e}"}
    return {"sql_executed": safe, **result.model_dump()}


@server.tool()
def ask_question(question: str) -> dict[str, Any]:
    """Answer a business question end to end with the built-in agent (needs an LLM API key)."""
    from .agent import SelfServeAgent
    from .llm import build_llm

    s = get_settings()
    agent = SelfServeAgent(build_llm(s.provider, s.model), _db(), max_retries=s.max_retries)
    resp = agent.ask(question)
    return resp.model_dump(exclude={"retrieved_contexts"})


def main() -> None:
    server.run()


if __name__ == "__main__":
    main()
