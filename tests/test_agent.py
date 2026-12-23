import json

from nbagent.agent import SelfServeAgent
from nbagent.llm import FakeLLM, parse_json_model
from nbagent.prompts import ANSWER_SYSTEM
from nbagent.schemas import SQLPlan


def _plan(sql: str, **kw) -> str:
    return json.dumps(
        {
            "sql": sql,
            "explanation": kw.get("explanation", "x"),
            "metrics_used": [],
            "assumptions": kw.get("assumptions", []),
        }
    )


def test_happy_path_with_oracle(oracle_llm, db, golden):
    agent = SelfServeAgent(oracle_llm, db)
    resp = agent.ask(golden[0].question)
    assert resp.success and resp.result.row_count == 1
    assert resp.sql.endswith("LIMIT 500")
    assert resp.answer == "Grounded summary of the result."
    assert len(resp.retrieved_contexts) > 0


def test_self_corrects_after_sql_error(db):
    replies = iter(
        [_plan("SELECT nonexistent_col FROM users"), _plan("SELECT COUNT(*) FROM users")]
    )

    def respond(system, user):
        return "ok" if system == ANSWER_SYSTEM else next(replies)

    llm = FakeLLM(respond)
    resp = SelfServeAgent(llm, db).ask("How many users?")
    assert resp.success
    assert len(resp.attempts) == 2 and resp.attempts[0].error
    # the retry prompt must contain the database error so the model can fix it
    assert "nonexistent_col" in llm.calls[1][1]


def test_destructive_sql_never_executes(db):
    llm = FakeLLM(lambda s, u: _plan("DROP TABLE users"))
    resp = SelfServeAgent(llm, db, max_retries=1).ask("Delete everything")
    assert not resp.success
    assert all("Forbidden" in a.error or "Only SELECT" in a.error for a in resp.attempts)
    assert db.execute("SELECT COUNT(*) FROM users").rows[0][0] > 0


def test_unanswerable_question_is_declined(db):
    llm = FakeLLM(lambda s, u: _plan("", explanation="NPS is not in the data."))
    resp = SelfServeAgent(llm, db).ask("What is our NPS?")
    assert not resp.success and "NPS" in resp.answer and resp.sql is None


def test_malformed_json_triggers_retry(db):
    replies = iter(["Sure! Here is the query: SELECT", _plan("SELECT COUNT(*) FROM users")])
    llm = FakeLLM(lambda s, u: "ok" if s == ANSWER_SYSTEM else next(replies))
    resp = SelfServeAgent(llm, db).ask("How many users?")
    assert resp.success and len(resp.attempts) == 2


def test_summary_prompt_contains_result(db):
    llm = FakeLLM(
        lambda s, u: "summary" if s == ANSWER_SYSTEM else _plan("SELECT COUNT(*) AS n FROM users")
    )
    SelfServeAgent(llm, db).ask("How many users?")
    answer_prompt = llm.calls[-1][1]
    assert "| n |" in answer_prompt


def test_parse_json_tolerates_fences_and_preamble():
    raw = 'Here you go:\n```json\n{"sql": "SELECT 1", "explanation": "e"}\n```'
    plan = parse_json_model(raw, SQLPlan)
    assert plan.sql == "SELECT 1" and plan.metrics_used == []
