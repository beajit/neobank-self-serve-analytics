import json
import re

import pytest

from nbagent.data.generate import build_database
from nbagent.db import ReadOnlyDatabase
from nbagent.evaluation import load_golden
from nbagent.llm import FakeLLM
from nbagent.prompts import ANSWER_SYSTEM

GOLDEN_PATH = "eval/golden_set.jsonl"


@pytest.fixture(scope="session")
def db_path(tmp_path_factory):
    return build_database(tmp_path_factory.mktemp("data") / "test.db", n_users=600, seed=11)


@pytest.fixture(scope="session")
def db(db_path):
    return ReadOnlyDatabase(db_path, timeout_s=5, max_rows=500)


@pytest.fixture(scope="session")
def golden():
    return load_golden(GOLDEN_PATH)


def _question(user_prompt: str) -> str:
    return re.search(r"QUESTION: (.*)", user_prompt).group(1).strip()


@pytest.fixture
def oracle_llm(golden):
    """Returns the reference SQL for golden questions: isolates pipeline mechanics from LLM
    quality, so these tests check plumbing, not model accuracy."""
    lookup = {c.question: c.reference_sql for c in golden}

    def respond(system: str, user: str) -> str:
        if system == ANSWER_SYSTEM:
            return "Grounded summary of the result."
        sql = lookup.get(_question(user), "")
        return json.dumps(
            {"sql": sql, "explanation": "oracle", "metrics_used": [], "assumptions": []}
        )

    return FakeLLM(respond)
