"""Golden eval for ai-data-analyst.

Runs the agent over a fixed set of questions against the sample dataset
and checks the reported key numbers and report text. Deterministic: the
stub/rule planner path is used, so the eval passes or fails on the code,
never on an LLM.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .agent import DataAnalystAgent
from .reporter import render_markdown


@dataclass
class EvalCaseResult:
    name: str
    question: str
    passed: bool
    failures: list[str] = field(default_factory=list)


@dataclass
class EvalSummary:
    results: list[EvalCaseResult] = field(default_factory=list)

    @property
    def passed(self) -> int:
        return sum(1 for r in self.results if r.passed)

    @property
    def total(self) -> int:
        return len(self.results)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "total": self.total,
            "cases": [
                {
                    "name": r.name,
                    "question": r.question,
                    "passed": r.passed,
                    "failures": r.failures,
                }
                for r in self.results
            ],
        }


def load_golden(path: str | Path) -> list[dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return list(data["cases"])


def run_golden(agent: DataAnalystAgent, golden_path: str | Path) -> EvalSummary:
    summary = EvalSummary()
    for case in load_golden(golden_path):
        failures: list[str] = []
        report = agent.analyze(case["question"])
        markdown = render_markdown(report)
        for check in case.get("checks", []):
            if check["type"] == "value":
                got = report.key_numbers.get(check["key"])
                expected = float(check["expected"])
                tolerance = float(check.get("tolerance", 0.01))
                if got is None:
                    failures.append(f"missing key number {check['key']!r}")
                elif abs(got - expected) > tolerance:
                    failures.append(
                        f"{check['key']}: got {got}, expected {expected}"
                    )
            elif check["type"] == "contains":
                if check["text"] not in markdown:
                    failures.append(f"report missing text {check['text']!r}")
            else:
                failures.append(f"unknown check type {check['type']!r}")
        if report.verification is not None and not report.verification.passed:
            failures.append("report verification failed")
        summary.results.append(
            EvalCaseResult(
                name=case["name"],
                question=case["question"],
                passed=not failures,
                failures=failures,
            )
        )
    return summary
