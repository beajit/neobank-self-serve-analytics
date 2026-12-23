"""The text-to-SQL agent.

Pipeline:  retrieve governed context -> plan SQL (structured output) -> static guard ->
read-only execution -> self-correct on error (bounded retries) -> grounded summary.
"""

from __future__ import annotations

import sqlite3
import time

from . import prompts
from .db import ReadOnlyDatabase
from .llm import LLM, parse_json_model
from .retrieval import Retriever, TfidfRetriever
from .schemas import AgentResponse, Attempt, QueryResult, SQLPlan
from .semantic import allowed_tables, schema_prompt
from .sql_guard import UnsafeSQLError, validate_sql


class SelfServeAgent:
    def __init__(
        self,
        llm: LLM,
        db: ReadOnlyDatabase,
        retriever: Retriever | None = None,
        max_retries: int = 2,
        top_k: int = 4,
    ) -> None:
        self.llm = llm
        self.db = db
        self.retriever = retriever or TfidfRetriever()
        self.max_retries = max_retries
        self.top_k = top_k
        self._system = prompts.SQL_SYSTEM.format(schema=schema_prompt())
        self._allowed = allowed_tables()

    # ---- public API -------------------------------------------------------------------
    def ask(self, question: str, summarize: bool = True) -> AgentResponse:
        t0 = time.perf_counter()
        contexts = [d.text for d in self.retriever.search(question, k=self.top_k)]
        user = prompts.SQL_USER.format(context="\n\n".join(contexts) or "(none)", question=question)
        attempts: list[Attempt] = []
        plan: SQLPlan | None = None
        result: QueryResult | None = None
        safe_sql: str | None = None

        for _ in range(self.max_retries + 1):
            raw = self.llm.complete(self._system, user)
            try:
                plan = parse_json_model(raw, SQLPlan)  # type: ignore[assignment]
            except ValueError as e:
                attempts.append(Attempt(sql=raw[:500], error=str(e)))
                user = user + "\n\n" + prompts.SQL_RETRY.format(sql=raw[:500], error=str(e))
                continue
            if not plan.sql.strip():  # model says it cannot be answered
                return self._finish(
                    question,
                    plan,
                    None,
                    None,
                    contexts,
                    attempts,
                    t0,
                    answer=plan.explanation
                    or "This question cannot be answered " "from the available data.",
                    success=False,
                )
            try:
                safe_sql = validate_sql(plan.sql, self._allowed, self.db.max_rows)
                result = self.db.execute(safe_sql)
                attempts.append(Attempt(sql=safe_sql))
                break
            except (UnsafeSQLError, sqlite3.Error) as e:
                attempts.append(Attempt(sql=plan.sql, error=f"{type(e).__name__}: {e}"))
                user = user + "\n\n" + prompts.SQL_RETRY.format(sql=plan.sql, error=str(e))
                safe_sql = None

        if result is None:
            last = attempts[-1].error if attempts else "unknown error"
            return self._finish(
                question,
                plan,
                None,
                None,
                contexts,
                attempts,
                t0,
                answer=f"I could not produce a valid query. Last error: {last}",
                success=False,
            )

        answer = (
            self._summarize(question, plan, safe_sql, result) if summarize else plan.explanation
        )
        return self._finish(question, plan, safe_sql, result, contexts, attempts, t0, answer)

    # ---- helpers ------------------------------------------------------------------------
    def _summarize(self, question: str, plan: SQLPlan, sql: str, result: QueryResult) -> str:
        if result.row_count == 0:
            return "The query returned no rows for this question."
        user = prompts.ANSWER_USER.format(
            question=question,
            assumptions="; ".join(plan.assumptions) or "none",
            sql=sql,
            row_count=result.row_count,
            truncated=", truncated" if result.truncated else "",
            table=result.to_markdown(max_rows=30),
        )
        return self.llm.complete(prompts.ANSWER_SYSTEM, user).strip()

    @staticmethod
    def _finish(
        question, plan, sql, result, contexts, attempts, t0, answer, success: bool = True
    ) -> AgentResponse:
        return AgentResponse(
            question=question,
            sql=sql,
            answer=answer,
            explanation=plan.explanation if plan else "",
            metrics_used=plan.metrics_used if plan else [],
            assumptions=plan.assumptions if plan else [],
            result=result,
            retrieved_contexts=contexts,
            attempts=attempts,
            success=success,
            latency_ms=int((time.perf_counter() - t0) * 1000),
        )
