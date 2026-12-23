import pytest

from nbagent.retrieval import TfidfRetriever
from nbagent.semantic import allowed_tables, load_semantic_layer, schema_prompt
from nbagent.sql_guard import validate_sql

METRICS = load_semantic_layer()["metrics"]


@pytest.mark.parametrize("metric", METRICS, ids=[m["name"] for m in METRICS])
def test_every_governed_metric_is_safe_and_runs(metric, db):
    safe = validate_sql(metric["sql"], allowed_tables())
    result = db.execute(safe)
    assert result.row_count > 0


def test_metric_names_unique():
    names = [m["name"] for m in METRICS]
    assert len(names) == len(set(names))


def test_schema_prompt_lists_all_tables():
    prompt = schema_prompt()
    for table in allowed_tables():
        assert f"TABLE {table}" in prompt


@pytest.mark.parametrize(
    "question,expected",
    [
        ("How many customers use us as their main bank account?", "metric:primary_bank_users"),
        ("What is premium churn this month?", "metric:subscription_churn_rate"),
        ("How much recurring revenue do plans generate?", "metric:mrr"),
        ("How many monthly actives did we have?", "metric:mau"),
    ],
)
def test_retriever_finds_governed_metric(question, expected):
    ids = [d.doc_id for d in TfidfRetriever().search(question, k=4)]
    assert expected in ids
