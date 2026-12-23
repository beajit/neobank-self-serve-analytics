"""Command line entry point: `nbagent <command>`."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path


def _cmd_generate(args: argparse.Namespace) -> None:
    from .data.generate import build_database

    print(f"Wrote {build_database(args.db, args.users, args.seed)}")


def _build_agent(args: argparse.Namespace):
    from .agent import SelfServeAgent
    from .config import get_settings
    from .db import ReadOnlyDatabase
    from .llm import build_llm

    s = get_settings()
    provider = args.provider or s.provider
    model = args.model or s.model
    db = ReadOnlyDatabase(args.db or s.db_path, s.query_timeout_s, s.max_rows)
    return SelfServeAgent(
        build_llm(provider, model), db, max_retries=s.max_retries, top_k=s.top_k_context
    ), db


def _cmd_ask(args: argparse.Namespace) -> None:
    agent, _ = _build_agent(args)
    resp = agent.ask(args.question)
    print(f"\nSQL:\n{resp.sql}\n")
    if resp.result:
        print(resp.result.to_markdown(20), "\n")
    print(f"Answer: {resp.answer}")
    if resp.assumptions:
        print(f"Assumptions: {'; '.join(resp.assumptions)}")
    print(f"({len(resp.attempts)} attempt(s), {resp.latency_ms} ms)")


def _cmd_eval(args: argparse.Namespace) -> None:
    from .evaluation import evaluate_agent, load_golden, save_results, summarize_results

    agent, db = _build_agent(args)
    cases = load_golden(args.golden)
    if args.limit:
        cases = cases[: args.limit]
    results = evaluate_agent(agent, db, cases, summarize=not args.no_summary)
    summary = summarize_results(results)
    summary.update(
        {"model": agent.llm.name, "run_at": datetime.now().isoformat(timespec="seconds")}
    )
    out = Path(args.out or f"eval/results/run_{datetime.now():%Y%m%d_%H%M%S}.json")
    save_results(results, summary, out)
    print(json.dumps(summary, indent=2))
    for r in results:
        if not r.execution_match:
            print(f"  MISS {r.id}: {r.question}")
    print(f"\nSaved {out}")


def _cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn

    uvicorn.run("nbagent.api:app", host=args.host, port=args.port)


def _cmd_mcp(_: argparse.Namespace) -> None:
    from .mcp_server import main

    main()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="nbagent", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    g = sub.add_parser("generate-data", help="build the synthetic SQLite database")
    g.add_argument("--db", default="data/neobank.db")
    g.add_argument("--users", type=int, default=4000)
    g.add_argument("--seed", type=int, default=7)
    g.set_defaults(func=_cmd_generate)

    for name, func, help_ in (
        ("ask", _cmd_ask, "ask one question"),
        ("eval", _cmd_eval, "run the golden-set evaluation"),
    ):
        s = sub.add_parser(name, help=help_)
        s.add_argument("--provider", default=None)
        s.add_argument("--model", default=None)
        s.add_argument("--db", default=None)
        if name == "ask":
            s.add_argument("question")
        else:
            s.add_argument("--golden", default="eval/golden_set.jsonl")
            s.add_argument("--out", default=None)
            s.add_argument("--limit", type=int, default=0)
            s.add_argument(
                "--no-summary",
                action="store_true",
                help="skip the answer-writing LLM call (faster, cheaper)",
            )
        s.set_defaults(func=func)

    sv = sub.add_parser("serve", help="run the FastAPI service")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)
    sv.set_defaults(func=_cmd_serve)

    m = sub.add_parser("mcp", help="run the MCP server over stdio")
    m.set_defaults(func=_cmd_mcp)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
