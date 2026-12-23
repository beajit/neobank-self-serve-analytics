import pytest

from nbagent.agent import SelfServeAgent
from nbagent.evaluation import evaluate_agent, results_match, row_f1, summarize_results
from nbagent.schemas import QueryResult
from nbagent.semantic import allowed_tables
from nbagent.sql_guard import validate_sql


def qr(columns, rows):
    return QueryResult(columns=columns, rows=rows, row_count=len(rows))


def test_match_ignores_column_names_and_order():
    ref = qr(["country", "n"], [["DE", 3], ["FR", 2]])
    pred = qr(["users", "cntry"], [[2, "FR"], [3, "DE"]])
    assert results_match(ref, pred, ordered=False)


def test_extra_predicted_columns_allowed_missing_not():
    ref = qr(["rate"], [[0.2178]])
    assert results_match(ref, qr(["mau", "rate"], [[2328, 0.2178]]), ordered=False)
    assert not results_match(qr(["a", "b"], [[1, 2]]), qr(["a"], [[1]]), ordered=False)


def test_numeric_rounding_tolerance():
    assert results_match(qr(["x"], [[0.21781]]), qr(["x"], [[0.218]]), ordered=False)
    assert not results_match(qr(["x"], [[0.21]]), qr(["x"], [[0.25]]), ordered=False)


def test_order_enforced_only_when_required():
    ref = qr(["m"], [["2026-01"], ["2026-02"]])
    pred = qr(["m"], [["2026-02"], ["2026-01"]])
    assert results_match(ref, pred, ordered=False)
    assert not results_match(ref, pred, ordered=True)


def test_row_f1_partial_credit():
    ref = qr(["c", "n"], [["DE", 1], ["FR", 2]])
    assert row_f1(ref, qr(["c", "n"], [["DE", 1]])) == pytest.approx(0.6667, abs=1e-3)


def test_golden_references_pass_guard_and_return_rows(golden, db):
    assert len(golden) >= 20
    for case in golden:
        res = db.execute(validate_sql(case.reference_sql, allowed_tables()))
        assert res.row_count > 0, case.id


def test_oracle_scores_perfectly(oracle_llm, db, golden):
    results = evaluate_agent(SelfServeAgent(oracle_llm, db), db, golden, summarize=False)
    summary = summarize_results(results)
    assert summary["execution_accuracy"] == 1.0
    assert summary["mean_row_f1"] == 1.0
