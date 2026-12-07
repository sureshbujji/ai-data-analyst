"""Command-line interface for ai-data-analyst."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .agent import DataAnalystAgent
from .config import Settings
from .connectors import Catalog, ConnectorError
from .eval import run_golden
from .planner import LLMPlanner, RulePlanner
from .providers import build_provider


def build_catalog(data_paths: list[str], max_rows: int) -> Catalog:
    catalog = Catalog(max_rows=max_rows)
    for raw in data_paths:
        path = Path(raw)
        suffix = path.suffix.lower()
        try:
            if suffix == ".csv":
                catalog.load_csv(path)
            elif suffix in (".db", ".sqlite", ".sqlite3"):
                catalog.load_sqlite(path)
            else:
                raise ConnectorError(f"unsupported data file: {path} (use .csv or .db)")
        except ConnectorError:
            catalog.close()
            raise
    return catalog


def build_agent(settings: Settings, data_paths: list[str]) -> DataAnalystAgent:
    catalog = build_catalog(data_paths, settings.max_rows)
    provider = build_provider(settings)
    planner = LLMPlanner(provider) if settings.provider != "stub" else RulePlanner()
    return DataAnalystAgent(
        catalog, planner=planner, provider=None, output_dir=settings.output_dir
    )


def cmd_ask(args: argparse.Namespace, settings: Settings) -> int:
    agent = build_agent(settings, args.data)
    report = agent.analyze(args.question)
    print(f"Report: {report.markdown_path}")
    print(f"Summary: {report.summary}")
    for key, value in report.key_numbers.items():
        print(f"  {key}: {value}")
    if report.verification is not None and not report.verification.passed:
        print("Verification FAILED:", file=sys.stderr)
        for issue in report.verification.issues:
            print(f"  [{issue.severity}] {issue.message}", file=sys.stderr)
        return 1
    return 0


def cmd_profile(args: argparse.Namespace, settings: Settings) -> int:
    catalog = build_catalog(args.data, settings.max_rows)
    for table in catalog.profile():
        print(f"{table.name}: {table.rows} rows")
        for col in table.columns:
            print(f"  {col.name} ({col.dtype}) distinct={col.distinct_count} nulls={col.null_count}")
    catalog.close()
    return 0


def cmd_plan(args: argparse.Namespace, settings: Settings) -> int:
    catalog = build_catalog(args.data, settings.max_rows)
    planner = RulePlanner()
    plan = planner.plan(args.question, catalog.profile())
    print(json.dumps(plan.to_dict(), indent=2))
    catalog.close()
    return 0


def cmd_eval(args: argparse.Namespace, settings: Settings) -> int:
    agent = build_agent(settings, args.data)
    summary = run_golden(agent, args.golden)
    for result in summary.results:
        mark = "PASS" if result.passed else "FAIL"
        print(f"[{mark}] {result.name}")
        for failure in result.failures:
            print(f"    - {failure}")
    print(f"Golden eval: {summary.passed}/{summary.total} passed")
    return 0 if summary.passed == summary.total else 1


def cmd_history(args: argparse.Namespace, settings: Settings) -> int:
    from .memory import Memory

    memory = Memory(Path(settings.output_dir) / "memory.json")
    for entry in memory.recent(args.n):
        print(f"- {entry.question} -> {entry.report_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ai-data-analyst",
        description="Autonomous data analyst agent: ask questions, get verified reports.",
    )
    parser.add_argument("--output", default=None, help="output directory (overrides env)")
    sub = parser.add_subparsers(dest="command", required=True)

    ask = sub.add_parser("ask", help="analyse a question and write a report")
    ask.add_argument("--data", action="append", required=True, help="CSV or SQLite file")
    ask.add_argument("--question", required=True)
    ask.set_defaults(func=cmd_ask)

    profile = sub.add_parser("profile", help="profile the loaded datasets")
    profile.add_argument("--data", action="append", required=True)
    profile.set_defaults(func=cmd_profile)

    plan = sub.add_parser("plan", help="show the analysis plan for a question")
    plan.add_argument("--data", action="append", required=True)
    plan.add_argument("--question", required=True)
    plan.set_defaults(func=cmd_plan)

    evaluation = sub.add_parser("eval", help="run the golden eval")
    evaluation.add_argument("--data", action="append", required=True)
    evaluation.add_argument("--golden", required=True)
    evaluation.set_defaults(func=cmd_eval)

    history = sub.add_parser("history", help="list past analyses")
    history.add_argument("-n", type=int, default=5)
    history.set_defaults(func=cmd_history)

    args = parser.parse_args(argv)
    settings = Settings.from_env()
    if args.output:
        settings.output_dir = args.output
    problems = settings.validate()
    if problems:
        for problem in problems:
            print(f"config error: {problem}", file=sys.stderr)
        return 2
    try:
        return args.func(args, settings)
    except ConnectorError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
