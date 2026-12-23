"""FastAPI service: `uvicorn nbagent.api:app --reload`."""

from __future__ import annotations

import sqlite3
from functools import lru_cache

from fastapi import Depends, FastAPI, HTTPException

from .agent import SelfServeAgent
from .config import get_settings
from .db import ReadOnlyDatabase
from .llm import build_llm
from .schemas import AgentResponse, AskRequest, QueryResult, SQLRequest
from .semantic import allowed_tables, load_semantic_layer
from .sql_guard import UnsafeSQLError, validate_sql

app = FastAPI(title="Neobank self-serve analytics", version="0.1.0")


@lru_cache(maxsize=1)
def get_db() -> ReadOnlyDatabase:
    s = get_settings()
    return ReadOnlyDatabase(s.db_path, s.query_timeout_s, s.max_rows)


@lru_cache(maxsize=1)
def get_agent() -> SelfServeAgent:
    s = get_settings()
    return SelfServeAgent(
        build_llm(s.provider, s.model), get_db(), max_retries=s.max_retries, top_k=s.top_k_context
    )


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/metrics")
def list_metrics() -> list[dict]:
    return [
        {"name": m["name"], "label": m["label"], "description": m["description"].strip()}
        for m in load_semantic_layer()["metrics"]
    ]


@app.post("/sql", response_model=QueryResult)
def run_sql(req: SQLRequest, db: ReadOnlyDatabase = Depends(get_db)) -> QueryResult:
    try:
        return db.execute(validate_sql(req.sql, allowed_tables(), db.max_rows))
    except UnsafeSQLError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except sqlite3.Error as e:
        raise HTTPException(status_code=422, detail=f"SQL error: {e}") from e


@app.post("/ask", response_model=AgentResponse)
def ask(req: AskRequest, agent: SelfServeAgent = Depends(get_agent)) -> AgentResponse:
    return agent.ask(req.question, summarize=req.summarize)
