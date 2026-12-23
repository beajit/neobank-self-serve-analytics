"""LLM-judged evaluation with RAGAS, run on top of an execution-accuracy run.

    nbagent eval --out eval/results/latest.json          # 1. deterministic eval
    python eval/ragas_eval.py eval/results/latest.json   # 2. RAGAS judge metrics

Metrics (ragas >= 0.4 collections API):
* SQLSemanticEquivalence - does the generated SQL mean the same as the reference SQL, given
  the schema? Catches answers that match by luck and flags equivalent queries that the strict
  execution check scored as misses (e.g. different but valid rounding).
* Faithfulness - is the natural-language answer supported by the retrieved context plus the
  actual query result? This is the hallucination check for the summary step.

The judge LLM is configured with NBAGENT_JUDGE_PROVIDER / NBAGENT_JUDGE_MODEL (defaults to the
agent provider). Using a different model family as judge than as agent reduces self-bias.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import statistics
from pathlib import Path

from nbagent.semantic import schema_prompt


def build_judge():
    from ragas.llms import llm_factory

    provider = os.getenv("NBAGENT_JUDGE_PROVIDER", os.getenv("NBAGENT_PROVIDER", "anthropic"))
    model = os.getenv("NBAGENT_JUDGE_MODEL", os.getenv("NBAGENT_MODEL", "claude-sonnet-5-6"))
    if provider == "anthropic":
        from anthropic import AsyncAnthropic

        return llm_factory(model, provider="anthropic", client=AsyncAnthropic(), max_tokens=2048)
    if provider == "azure_openai":
        from openai import AsyncAzureOpenAI

        client = AsyncAzureOpenAI(
            api_key=os.environ["AZURE_OPENAI_API_KEY"],
            azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21"),
        )
        return llm_factory(model, provider="openai", client=client)
    from openai import AsyncOpenAI

    return llm_factory(model, provider="openai", client=AsyncOpenAI())


async def score_case(case: dict, sql_metric, faith_metric, schema: str) -> dict:
    out = {"id": case["id"], "sql_semantic_equivalence": None, "faithfulness": None}
    if case.get("predicted_sql"):
        try:
            r = await sql_metric.ascore(
                response=case["predicted_sql"],
                reference=case["reference_sql"],
                reference_contexts=[schema],
            )
            out["sql_semantic_equivalence"] = float(r.value)
        except Exception as e:  # keep going: one judge failure should not kill the run
            out["sql_error"] = str(e)[:200]
    if case.get("answer") and case.get("result_preview"):
        contexts = [*case.get("retrieved_contexts", []), "QUERY RESULT:\n" + case["result_preview"]]
        try:
            r = await faith_metric.ascore(
                user_input=case["question"], response=case["answer"], retrieved_contexts=contexts
            )
            out["faithfulness"] = float(r.value)
        except Exception as e:
            out["faithfulness_error"] = str(e)[:200]
    return out


def _mean(values: list[float | None]) -> float | None:
    vals = [v for v in values if v is not None and not math.isnan(v)]
    return round(statistics.mean(vals), 4) if vals else None


async def main_async(run_path: Path, concurrency: int) -> dict:
    from ragas.metrics.collections import Faithfulness, SQLSemanticEquivalence

    run = json.loads(run_path.read_text(encoding="utf-8"))
    judge = build_judge()
    sql_metric, faith_metric = SQLSemanticEquivalence(llm=judge), Faithfulness(llm=judge)
    schema = schema_prompt()
    sem = asyncio.Semaphore(concurrency)

    async def bounded(case):
        async with sem:
            return await score_case(case, sql_metric, faith_metric, schema)

    scores = await asyncio.gather(*(bounded(c) for c in run["cases"]))
    summary = {
        "sql_semantic_equivalence": _mean([s["sql_semantic_equivalence"] for s in scores]),
        "faithfulness": _mean([s["faithfulness"] for s in scores]),
        "cases_scored": len(scores),
    }
    run["ragas"] = {"summary": summary, "cases": scores}
    run_path.write_text(json.dumps(run, indent=2, default=str), encoding="utf-8")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path, help="JSON file written by `nbagent eval`")
    p.add_argument("--concurrency", type=int, default=4)
    args = p.parse_args()
    summary = asyncio.run(main_async(args.run, args.concurrency))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
