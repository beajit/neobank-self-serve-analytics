from fastapi.testclient import TestClient

from nbagent import api
from nbagent.agent import SelfServeAgent


def _client(db, llm=None):
    api.app.dependency_overrides[api.get_db] = lambda: db
    if llm is not None:
        api.app.dependency_overrides[api.get_agent] = lambda: SelfServeAgent(llm, db)
    return TestClient(api.app)


def test_health_and_metrics(db):
    c = _client(db)
    assert c.get("/health").json() == {"status": "ok"}
    names = {m["name"] for m in c.get("/metrics").json()}
    assert {"mau", "primary_bank_rate", "mrr"} <= names


def test_sql_endpoint_blocks_writes(db):
    c = _client(db)
    assert c.post("/sql", json={"sql": "DELETE FROM users"}).status_code == 400
    ok = c.post("/sql", json={"sql": "SELECT COUNT(*) AS n FROM users"})
    assert ok.status_code == 200 and ok.json()["columns"] == ["n"]


def test_ask_endpoint(db, oracle_llm, golden):
    c = _client(db, oracle_llm)
    body = c.post("/ask", json={"question": golden[2].question}).json()
    assert body["success"] and body["result"]["row_count"] == 1
    api.app.dependency_overrides.clear()
