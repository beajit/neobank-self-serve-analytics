"""Pydantic models: the structured contract between the LLM, the agent and its callers."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class SQLPlan(BaseModel):
    """What the LLM must return. Validated before anything touches the database."""

    sql: str = Field(description="A single read-only SQLite SELECT statement")
    explanation: str = Field(description="One or two sentences on how the query answers it")
    metrics_used: list[str] = Field(
        default_factory=list, description="Names of governed metrics reused, if any"
    )
    assumptions: list[str] = Field(
        default_factory=list, description="Interpretation choices, e.g. which month was used"
    )


class QueryResult(BaseModel):
    columns: list[str]
    rows: list[list[Any]]
    row_count: int
    truncated: bool = False

    def to_records(self) -> list[dict[str, Any]]:
        return [dict(zip(self.columns, r, strict=True)) for r in self.rows]

    def to_markdown(self, max_rows: int = 20) -> str:
        if not self.columns:
            return "(no columns)"
        head = "| " + " | ".join(self.columns) + " |"
        sep = "| " + " | ".join("---" for _ in self.columns) + " |"
        body = [
            "| " + " | ".join("" if v is None else str(v) for v in r) + " |"
            for r in self.rows[:max_rows]
        ]
        more = [f"... {self.row_count - max_rows} more rows"] if self.row_count > max_rows else []
        return "\n".join([head, sep, *body, *more])


class Attempt(BaseModel):
    sql: str
    error: str | None = None


class AgentResponse(BaseModel):
    question: str
    sql: str | None
    answer: str
    explanation: str = ""
    metrics_used: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    result: QueryResult | None = None
    retrieved_contexts: list[str] = Field(default_factory=list)
    attempts: list[Attempt] = Field(default_factory=list)
    success: bool = True
    latency_ms: int = 0


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    summarize: bool = True


class SQLRequest(BaseModel):
    sql: str = Field(min_length=6, max_length=10_000)
