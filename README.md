# Neobank Self-Serve Analytics Agent

A governed **text-to-SQL agent and MCP server** that lets product and business teams ask
questions like *"What was our primary bank rate in June?"* or *"What was paid-plan churn last
month?"* in plain English and get a correct, auditable answer, without writing SQL and without
being able to break anything.

Built on a **synthetic neobank dataset** (users, app activity, transactions, paid
subscriptions) so the whole project runs locally with no real customer data.

![ci](https://github.com/beajit/neobank-self-serve-analytics/actions/workflows/ci.yml/badge.svg)

---

## Why this exists

Self-serve analytics with LLMs usually fails in one of three ways:

1. **Metric drift.** Two people ask for "churn" and get two different definitions.
2. **Unsafe execution.** Generated SQL is run with write access, or against tables it should
   never see.
3. **No measurement.** Nobody knows how often the answers are actually right.

This project addresses each one directly.

| Problem | What this repo does |
|---|---|
| Metric drift | A YAML **semantic layer** of governed metrics (MAU, primary bank rate, MRR, ARPPU, churn, cohort retention...). The agent retrieves the relevant definitions and is instructed to reuse them verbatim. |
| Unsafe execution | **Defence in depth:** a `sqlglot` AST guard (single SELECT only, table allow-list, no PRAGMA/ATTACH, auto-LIMIT) *and* a read-only SQLite connection with a query timeout. Tests prove a `DELETE` fails even if the guard is bypassed. |
| No measurement | A 22-question **golden set** with hand-written reference SQL, scored by **execution accuracy**, plus **RAGAS** LLM-judge metrics (SQL semantic equivalence, answer faithfulness). |

## Architecture

```mermaid
flowchart LR
    Q[Business question] --> R[Retriever<br/>TF-IDF over semantic layer]
    R --> P[LLM: plan SQL<br/>Pydantic-validated JSON]
    P --> G{SQL guard<br/>sqlglot AST}
    G -- rejected --> P
    G -- safe --> X[(Read-only SQLite<br/>timeout + row cap)]
    X -- error --> P
    X -- rows --> S[LLM: grounded summary]
    S --> A[Answer + SQL + assumptions]

    subgraph Interfaces
      CLI[nbagent CLI]
      API[FastAPI /ask /sql /metrics]
      MCP[MCP server<br/>Claude Desktop, any MCP client]
    end
```

Key design choices:

* **Structured output contract.** The model must return `{sql, explanation, metrics_used,
  assumptions}`, validated with Pydantic. Malformed output triggers a bounded retry.
* **Self-correction loop.** Guard rejections and database errors are fed back to the model
  (max 2 retries by default), and every attempt is recorded in the response for auditability.
* **Grounded summaries.** The answer-writing step only sees the executed SQL and the result
  table, and is told not to introduce numbers that are not in it. RAGAS faithfulness measures
  whether that holds.
* **Provider-agnostic.** Anthropic, OpenAI and Azure OpenAI behind a one-method interface.
  Tests use a deterministic fake, so CI needs no API key.
* **Swappable retrieval.** TF-IDF by default (deterministic, zero cost). The `Retriever`
  protocol is one method, so an embedding retriever over Chroma, FAISS or Azure AI Search can be
  plugged in without touching the agent.

## The dataset

`nbagent generate-data` builds `data/neobank.db` (about 4,000 users and 370k transactions, Jan 2025
to Jun 2026, in a few seconds). The data is synthetic but generated from a behavioural model,
so relationships an analyst would expect actually exist:

* each user has a latent engagement score, shifted by acquisition-channel quality;
* engaged users are more likely to move their salary over and become **primary bank** users;
* primary bank users make more recurring payments, convert to paid plans more often and churn
  less;
* paid users open the app more.

| Table | Grain | Notes |
|---|---|---|
| `users` | user | signup date, country, acquisition channel, device, age band |
| `monthly_activity` | user x month | sessions, active days (row exists only if active) |
| `transactions` | transaction | direct deposits, recurring payments, card payments, transfers, ATM |
| `subscriptions` | plan period | plus / premium / metal; upgrades and downgrades close and reopen periods |

**Primary bank user (governed definition):** in a calendar month, at least one direct deposit
of 500 EUR or more *and* at least two recurring payments.

## Quickstart

```bash
git clone https://github.com/beajit/neobank-self-serve-analytics.git
cd neobank-self-serve-analytics
python -m venv .venv && source .venv/bin/activate
pip install -e ".[anthropic,openai,mcp,dev]"

nbagent generate-data            # build data/neobank.db
pytest                           # 66 tests, no API key needed

cp .env.example .env             # add an API key, then: export $(grep -v '^#' .env | xargs)
nbagent ask "What was the primary bank rate in June 2026?"
```

Illustrative output (figures come from the default seed; your answer wording and latency will differ):

```
SQL:
WITH monthly AS (...) SELECT ... AS primary_bank_rate ... LIMIT 500

| month      | mau  | primary_bank_users | primary_bank_rate |
| 2026-06-01 | 2328 | 507                | 0.2178            |

Answer: In June 2026, 507 of 2,328 monthly active users (21.8%) met the primary bank definition ...
Assumptions: Used the governed primary_bank_rate definition
(1 attempt(s), ... ms)
```

### Use it from Claude Desktop (MCP)

The MCP server exposes `describe_schema`, `list_metrics`, `get_metric_definition`, a guarded
read-only `run_sql`, and `ask_question` (the full agent). Add this to your Claude Desktop
config (see `docs/claude_desktop_config.example.json`):

```json
{
  "mcpServers": {
    "neobank-analytics": {
      "command": "nbagent",
      "args": ["mcp"],
      "env": { "NBAGENT_DB_PATH": "/absolute/path/to/data/neobank.db" }
    }
  }
}
```

With MCP, the client's model does the reasoning and only the first four tools are needed, so
no separate API key is required for `run_sql`-based exploration.

### REST API

```bash
nbagent serve                    # http://127.0.0.1:8000/docs
curl -X POST localhost:8000/ask -H "content-type: application/json" \
     -d '{"question": "Break down MRR by plan at the end of June 2026."}'
```

Or `make docker` to build and run the container.

## Evaluation

Two layers, deliberately separated:

**1. Execution accuracy (deterministic, the headline metric).**
`eval/golden_set.jsonl` has 22 questions across engagement, primary banking and
subscriptions, tagged by difficulty. Reference SQL lives in `eval/build_golden.py` and is
reviewed by hand. A prediction counts as correct when its result set matches the reference
after numeric rounding. Column names and order are ignored, extra columns are allowed, and row
order is enforced only when the reference has an `ORDER BY`. Row-level F1 gives partial credit.

```bash
nbagent eval --out eval/results/latest.json
```

Reports execution accuracy, mean row F1, first-try success rate (how often self-correction
was *not* needed), median latency, and accuracy by tag.

**2. RAGAS judge metrics.**

```bash
pip install -e ".[eval]"
python eval/ragas_eval.py eval/results/latest.json
```

* `SQLSemanticEquivalence`: does the generated SQL mean the same as the reference?
* `Faithfulness`: is the written answer supported by the retrieved context and the actual
  query result? This is the hallucination check.

Set `NBAGENT_JUDGE_PROVIDER` / `NBAGENT_JUDGE_MODEL` to judge with a different model family
than the one that generated the answer, which reduces self-preference bias.

### Results

| Model | Execution accuracy | Mean row F1 | First-try success | RAGAS faithfulness | Run date |
|---|---|---|---|---|---|
| *run `make eval` and `make ragas`, then record results here* | | | | | |

## Testing

`pytest` runs 66 tests with no network access. They cover:

* **Data contract:** determinism per seed, referential integrity, no transactions before
  signup, non-overlapping subscription periods, and the behavioural signal the dataset is
  supposed to contain.
* **Safety:** 13 classes of unsafe SQL rejected by the guard; read-only connection blocks
  writes independently; long queries are interrupted.
* **Semantic layer:** every governed metric passes the guard and runs; the retriever finds the
  right metric for synonyms ("main bank account" retrieves `primary_bank_users`).
* **Agent mechanics:** self-correction after a SQL error, retry on malformed JSON,
  destructive SQL never executed, unanswerable questions declined, summary prompt grounded in
  the result.
* **Evaluator:** column-permutation matching, rounding tolerance, order sensitivity, partial
  credit, and an oracle run that must score 100%.
* **Interfaces:** FastAPI endpoints and MCP tools, plus an end-to-end CLI run.

## Project structure

```
src/nbagent/
  data/generate.py      synthetic data model -> SQLite
  semantic_layer/       tables.yaml (schema docs), metrics.yaml (governed metrics + glossary)
  semantic.py           loads the semantic layer, builds prompt context and documents
  retrieval.py          Retriever protocol + TF-IDF implementation
  sql_guard.py          sqlglot AST validation
  db.py                 read-only connection, timeout, row cap
  llm.py                Anthropic / OpenAI / Azure OpenAI / Fake behind one interface
  prompts.py            versionable prompt templates
  agent.py              retrieve -> plan -> guard -> execute -> self-correct -> summarise
  evaluation.py         execution accuracy, row F1, reporting
  api.py                FastAPI service
  mcp_server.py         MCP tools
  cli.py                `nbagent` command
eval/
  build_golden.py       golden set source of truth (reference SQL)
  golden_set.jsonl      generated golden set
  ragas_eval.py         RAGAS judge metrics
tests/                  pytest suite
```

## Limitations and next steps

* SQLite stands in for a warehouse. Moving to BigQuery, Snowflake or Postgres means changing
  the `sqlglot` dialect and the connection class. The guard and agent are dialect-agnostic.
* The golden set is small (22 cases) and written by one person. A production version would
  grow it from real user questions and track accuracy per release.
* Access control is table-level. Row-level security, PII masking and per-team metric
  ownership would be the next layer.
* The semantic layer is hand-written YAML. In production it would be generated from the dbt
  or semantic-model definitions the data team already maintains, so there is a single source
  of truth.

## Disclaimer

All data is synthetic and generated by `src/nbagent/data/generate.py`. This is a personal
portfolio project and is not affiliated with any bank or employer.

## License

MIT
