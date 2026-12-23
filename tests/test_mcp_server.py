import pytest

mcp_server = pytest.importorskip("nbagent.mcp_server")


@pytest.fixture(autouse=True)
def _point_at_test_db(db_path, monkeypatch):
    monkeypatch.setenv("NBAGENT_DB_PATH", str(db_path))


def test_list_and_get_metric():
    names = {m["name"] for m in mcp_server.list_metrics()}
    assert "primary_bank_rate" in names
    assert "sql" in mcp_server.get_metric_definition("mrr")
    assert "error" in mcp_server.get_metric_definition("does_not_exist")


def test_run_sql_tool_is_guarded():
    assert "Rejected" in mcp_server.run_sql("DROP TABLE users")["error"]
    out = mcp_server.run_sql("SELECT COUNT(*) AS n FROM users")
    assert out["rows"][0][0] == 600 and "LIMIT" in out["sql_executed"]


def test_describe_schema():
    assert "TABLE subscriptions" in mcp_server.describe_schema()
