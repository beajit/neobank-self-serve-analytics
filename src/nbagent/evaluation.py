"""Deterministic text-to-SQL evaluation: execution accuracy against a golden set.

Two result sets are considered equal when, after numeric rounding, the predicted result
contains a column-permutation that matches the reference row multiset. Extra predicted
columns are allowed (an analyst adding a helpful column is not wrong); missing ones are not.
Row order only matters when the reference SQL has an ORDER BY.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from itertools import permutations
from pathlib import Path
from typing import Any

from .agent import SelfServeAgent
from .db import ReadOnlyDatabase
from .schemas import QueryResult


@dataclass
class GoldenCase:
    id: str
    question: str
    reference_sql: str
    tags: list[str]


@dataclass
class CaseResult:
    id: str
    question: str
    tags: list[str]
    reference_sql: str
    predicted_sql: str | None
    execution_match: bool
    row_f1: float
    attempts: int
    latency_ms: int
    answer: str
    retrieved_contexts: list[str]
    result_preview: str
    reference_preview: str
    error: str | None = None


def load_golden(path: str | Path) -> list[GoldenCase]:
    cases = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            cases.append(GoldenCase(**json.loads(line)))
    return cases


def _norm(v: Any, ndigits: int = 2) -> Any:
    if isinstance(v, float):
        return round(v, ndigits)
    if isinstance(v, int) and not isinstance(v, bool):
        return round(float(v), ndigits)
    return v


def _columns(result: QueryResult) -> list[list[Any]]:
    return [[_norm(r[i]) for r in result.rows] for i in range(len(result.columns))]


def _match_columns(ref: QueryResult, pred: QueryResult) -> list[int] | None:
    """Map each reference column to a distinct predicted column with the same value multiset."""
    ref_cols, pred_cols = _columns(ref), _columns(pred)
    candidates = []
    for rc in ref_cols:
        rc_counter = Counter(map(repr, rc))
        candidates.append(
            [j for j, pc in enumerate(pred_cols) if Counter(map(repr, pc)) == rc_counter]
        )
    if any(not c for c in candidates):
        return None
    if len(ref_cols) <= 6:  # small: try exact assignment
        for combo in permutations(range(len(pred_cols)), len(ref_cols)):
            if all(combo[i] in candidates[i] for i in range(len(ref_cols))):
                return list(combo)
        return None
    used: set[int] = set()
    mapping = []
    for c in candidates:
        free = [j for j in c if j not in used]
        if not free:
            return None
        used.add(free[0])
        mapping.append(free[0])
    return mapping


def results_match(ref: QueryResult, pred: QueryResult, ordered: bool) -> bool:
    if ref.row_count != pred.row_count:
        return False
    if ref.row_count == 0:
        return True
    mapping = _match_columns(ref, pred)
    if mapping is None:
        return False
    ref_rows = [tuple(_norm(v) for v in r) for r in ref.rows]
    pred_rows = [tuple(_norm(r[j]) for j in mapping) for r in pred.rows]
    if ordered:
        return ref_rows == pred_rows
    return Counter(map(repr, ref_rows)) == Counter(map(repr, pred_rows))


def row_f1(ref: QueryResult, pred: QueryResult) -> float:
    """Partial credit: F1 over rows, using the best column mapping (0 if none found)."""
    if ref.row_count == 0 and pred.row_count == 0:
        return 1.0
    mapping = _match_columns(ref, pred) if pred.row_count else None
    if mapping is None:
        # fall back to rows restricted to the first k columns
        k = min(len(ref.columns), len(pred.columns))
        mapping = list(range(k))
        ref_rows = Counter(repr(tuple(_norm(v) for v in r[:k])) for r in ref.rows)
    else:
        ref_rows = Counter(repr(tuple(_norm(v) for v in r)) for r in ref.rows)
    pred_rows = Counter(repr(tuple(_norm(r[j]) for j in mapping)) for r in pred.rows)
    overlap = sum((ref_rows & pred_rows).values())
    if overlap == 0:
        return 0.0
    precision = overlap / sum(pred_rows.values())
    recall = overlap / sum(ref_rows.values())
    return round(2 * precision * recall / (precision + recall), 4)


def _ordered(sql: str) -> bool:
    return re.search(r"\border\s+by\b", sql, re.IGNORECASE) is not None


def evaluate_agent(
    agent: SelfServeAgent, db: ReadOnlyDatabase, cases: list[GoldenCase], summarize: bool = True
) -> list[CaseResult]:
    out: list[CaseResult] = []
    for case in cases:
        ref = db.execute(case.reference_sql)
        resp = agent.ask(case.question, summarize=summarize)
        pred = resp.result
        error = None if resp.success else resp.answer
        match = bool(pred is not None and results_match(ref, pred, _ordered(case.reference_sql)))
        f1 = row_f1(ref, pred) if pred is not None else 0.0
        out.append(
            CaseResult(
                id=case.id,
                question=case.question,
                tags=case.tags,
                reference_sql=case.reference_sql,
                predicted_sql=resp.sql,
                execution_match=match,
                row_f1=f1,
                attempts=len(resp.attempts),
                latency_ms=resp.latency_ms,
                answer=resp.answer,
                retrieved_contexts=resp.retrieved_contexts,
                result_preview=pred.to_markdown(10) if pred else "",
                reference_preview=ref.to_markdown(10),
                error=error,
            )
        )
    return out


def summarize_results(results: list[CaseResult]) -> dict[str, Any]:
    n = len(results)
    by_tag: dict[str, list[bool]] = {}
    for r in results:
        for t in r.tags:
            by_tag.setdefault(t, []).append(r.execution_match)
    return {
        "cases": n,
        "execution_accuracy": round(sum(r.execution_match for r in results) / n, 4) if n else 0,
        "mean_row_f1": round(sum(r.row_f1 for r in results) / n, 4) if n else 0,
        "first_try_success_rate": round(
            sum(r.attempts == 1 and r.error is None for r in results) / n, 4
        )
        if n
        else 0,
        "median_latency_ms": sorted(r.latency_ms for r in results)[n // 2] if n else 0,
        "accuracy_by_tag": {t: round(sum(v) / len(v), 4) for t, v in sorted(by_tag.items())},
    }


def save_results(results: list[CaseResult], summary: dict[str, Any], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {"summary": summary, "cases": [asdict(r) for r in results]}, indent=2, default=str
        ),
        encoding="utf-8",
    )
    return path
