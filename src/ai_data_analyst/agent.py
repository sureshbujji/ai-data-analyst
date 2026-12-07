"""Orchestration for ai-data-analyst.

:class:`DataAnalystAgent` runs the full pipeline: plan → execute → verify
→ synthesise findings → chart → report → remember. Synthesis turns raw
step results into human findings and a ``key_numbers`` map that the golden
eval checks, so numbers in a report are always traceable to a step result.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .connectors import Catalog
from .executor import Executor
from .memory import Memory
from .models import (
    AnalysisPlan,
    ChartSpec,
    Finding,
    Report,
    StepKind,
    StepResult,
    VerificationResult,
)
from .planner import LLMPlanner, RulePlanner
from .providers import LLMProvider
from .reporter import render_markdown, write_report
from .verifier import verify_report, verify_results
from .visualizer import bar_chart, line_chart


def _slug(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:40] or "analysis"


def _fmt(value: float) -> str:
    return f"{value:,.2f}"


class DataAnalystAgent:
    def __init__(
        self,
        catalog: Catalog,
        planner: RulePlanner | LLMPlanner | None = None,
        provider: LLMProvider | None = None,
        output_dir: str | Path = "output",
        make_charts: bool = True,
    ) -> None:
        self.catalog = catalog
        if planner is not None:
            self.planner = planner
        elif provider is not None:
            self.planner = LLMPlanner(provider)
        else:
            self.planner = RulePlanner()
        self.executor = Executor(catalog)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.memory = Memory(self.output_dir / "memory.json")
        self.make_charts = make_charts

    # -- public API ------------------------------------------------------
    def analyze(self, question: str) -> Report:
        profiles = self.catalog.profile()
        plan = self.planner.plan(question, profiles)
        results = [self.executor.execute(step) for step in plan.steps]
        verification = verify_results(results, plan, self.catalog)
        findings, key_numbers = self._synthesize(plan, results)
        report = Report(
            question=question,
            summary=self._summarise(findings),
            findings=findings,
            tables=results,
            key_numbers=key_numbers,
            caveats=list(plan.assumptions),
            verification=verification,
            plan=plan,
        )
        report.verification = self._combine_verification(report, verification)
        if self.make_charts:
            report.charts = self._chart(plan, results)
        report.markdown_path = self._write(report)
        self.memory.remember(
            question, report.markdown_path, report.summary, report.key_numbers
        )
        return report

    def follow_up(self, question: str) -> Report:
        prior = self.memory.recall(question)
        report = self.analyze(question)
        if prior:
            context = "; ".join(f"{e.question}" for e in prior)
            report.caveats.append(f"Follow-up to earlier analysis: {context}")
            for entry in prior:
                for key, value in entry.key_numbers.items():
                    report.key_numbers.setdefault(f"prior_{key}", value)
            report.markdown_path = self._write(report)
        return report

    # -- internals -------------------------------------------------------
    def _combine_verification(
        self, report: Report, step_verification: VerificationResult
    ) -> VerificationResult:
        report_check = verify_report(report)
        issues = step_verification.issues + report_check.issues
        errors = [i for i in issues if i.severity == "error"]
        return VerificationResult(passed=not errors, issues=issues)

    def _summarise(self, findings: list[Finding]) -> str:
        if not findings:
            return "Analysis complete; no findings were produced."
        lead = findings[0].text
        if len(findings) == 1:
            return lead
        return f"{lead} {len(findings) - 1} further finding(s) in the report."

    def _synthesize(
        self, plan: AnalysisPlan, results: list[StepResult]
    ) -> tuple[list[Finding], dict[str, float]]:
        findings: list[Finding] = []
        key_numbers: dict[str, float] = {}
        steps = {s.id: s for s in plan.steps}
        for result in results:
            step = steps.get(result.step_id)
            if step is None:
                continue
            kind = step.kind
            params = step.params
            measure = params.get("measure", "")
            table = params.get("table", "")
            if kind == StepKind.AGGREGATE and not params.get("group_by"):
                value = float(result.records[0][measure])
                key_numbers[f"total_{measure}"] = value
                rows = len(self.catalog.table(table)) if table else 0
                key_numbers[f"row_count_{table}"] = float(rows)
                findings.append(
                    Finding(
                        title=f"Total {measure}",
                        text=f"Total {measure} is {_fmt(value)} across {rows} rows.",
                        evidence=[f"SUM({measure}) = {_fmt(value)}"],
                        step_id=result.step_id,
                        value=value,
                        value_label=f"total_{measure}",
                    )
                )
            elif kind in (StepKind.AGGREGATE, StepKind.TOP_N) and params.get("group_by"):
                group_by = params["group_by"]
                rows = sorted(result.records, key=lambda r: float(r[measure]), reverse=True)
                total = sum(float(r[measure]) for r in rows)
                top = rows[0]
                top_value = float(top[measure])
                key_numbers[f"top_{group_by}_{measure}"] = top_value
                share = 100.0 * top_value / total if total else 0.0
                findings.append(
                    Finding(
                        title=f"Top {group_by} by {measure}",
                        text=(
                            f"{top[group_by]} leads with {_fmt(top_value)} "
                            f"({share:.1f}% of the {_fmt(total)} total)."
                        ),
                        evidence=[
                            f"{r[group_by]}: {_fmt(float(r[measure]))}" for r in rows
                        ],
                        step_id=result.step_id,
                        value=top_value,
                        value_label=f"top_{group_by}_{measure}",
                    )
                )
            elif kind == StepKind.COMPARE:
                group_by = params["group_by"]
                for row in result.records:
                    key_numbers[f"{measure}_{_slug(str(row[group_by]))}"] = float(
                        row[measure]
                    )
                ranked = sorted(
                    result.records, key=lambda r: float(r[measure]), reverse=True
                )
                lead, second = ranked[0], ranked[1] if len(ranked) > 1 else None
                text = f"{lead[group_by]} leads with {_fmt(float(lead[measure]))}."
                if second is not None:
                    text += f" {second[group_by]} follows with {_fmt(float(second[measure]))}."
                findings.append(
                    Finding(
                        title=f"{measure} by {group_by}",
                        text=text,
                        evidence=[
                            f"{r[group_by]}: {_fmt(float(r[measure]))}"
                            for r in result.records
                        ],
                        step_id=result.step_id,
                    )
                )
            elif kind == StepKind.TIMESERIES:
                date_col = params["date_col"]
                rows = result.records
                best = max(rows, key=lambda r: float(r[measure]))
                worst = min(rows, key=lambda r: float(r[measure]))
                period = "month" if params.get("freq", "M") == "M" else "period"
                key_numbers[f"best_{period}_{measure}"] = float(best[measure])
                key_numbers[f"worst_{period}_{measure}"] = float(worst[measure])
                findings.append(
                    Finding(
                        title=f"{measure} trend over time",
                        text=(
                            f"Best {period}: {best[date_col]} with {_fmt(float(best[measure]))}; "
                            f"weakest {period}: {worst[date_col]} with {_fmt(float(worst[measure]))}."
                        ),
                        evidence=[
                            f"{r[date_col]}: {_fmt(float(r[measure]))}" for r in rows
                        ],
                        step_id=result.step_id,
                        value=float(best[measure]),
                        value_label=f"best_{period}_{measure}",
                    )
                )
            elif kind == StepKind.DESCRIBE:
                numeric_rows = [
                    row for row in result.records if row.get("mean") is not None
                ]
                for row in numeric_rows:
                    key_numbers[f"avg_{row['index']}"] = float(row["mean"])
                    key_numbers[f"count_{row['index']}"] = float(row["count"])
                target = next(
                    (row for row in numeric_rows if row["index"] == "revenue"),
                    numeric_rows[0] if numeric_rows else None,
                )
                if target is not None:
                    mean = float(target["mean"])
                    count = int(target["count"])
                    findings.append(
                        Finding(
                            title=f"Average {target['index']}",
                            text=(
                                f"Average {target['index']} is {_fmt(mean)} "
                                f"across {count} records."
                            ),
                            evidence=[f"mean({target['index']}) = {_fmt(mean)}"],
                            step_id=result.step_id,
                            value=mean,
                            value_label=f"avg_{target['index']}",
                        )
                    )
            elif kind == StepKind.CORRELATE:
                best_pair: tuple[str, str, float] | None = None
                cols = [c for c in result.columns if c != "index"]
                for row in result.records:
                    for col in cols:
                        if row["index"] == col:
                            continue
                        value = float(row[col])
                        if best_pair is None or abs(value) > abs(best_pair[2]):
                            best_pair = (str(row["index"]), col, value)
                if best_pair:
                    a, b, value = best_pair
                    key_numbers[f"corr_{_slug(a)}_{_slug(b)}"] = value
                    findings.append(
                        Finding(
                            title="Strongest correlation",
                            text=f"{a} and {b} correlate at {value:.2f}.",
                            evidence=[f"corr({a}, {b}) = {value:.4f}"],
                            confidence="medium",
                            step_id=result.step_id,
                            value=value,
                            value_label=f"corr_{_slug(a)}_{_slug(b)}",
                        )
                    )
            elif kind == StepKind.SQL:
                findings.append(
                    Finding(
                        title="Custom query result",
                        text=f"Query returned {len(result.records)} rows.",
                        evidence=[result.summary],
                        confidence="medium",
                        step_id=result.step_id,
                    )
                )
        return findings, key_numbers

    def _chart(self, plan: AnalysisPlan, results: list[StepResult]) -> list[ChartSpec]:
        charts: list[ChartSpec] = []
        chart_dir = self.output_dir / "charts"
        steps = {s.id: s for s in plan.steps}
        for result in results:
            step = steps.get(result.step_id)
            if step is None or not result.records:
                continue
            params = step.params
            measure = params.get("measure", "")
            try:
                if step.kind == StepKind.TIMESERIES:
                    path = line_chart(
                        result.records,
                        params["date_col"],
                        measure,
                        f"{measure} over time",
                        chart_dir / f"{result.step_id}_timeseries.png",
                    )
                    charts.append(
                        ChartSpec(
                            kind="line",
                            title=f"{measure} over time",
                            x=params["date_col"],
                            y=measure,
                            path=path,
                            step_id=result.step_id,
                        )
                    )
                elif step.kind in (StepKind.AGGREGATE, StepKind.TOP_N, StepKind.COMPARE):
                    group_by = params.get("group_by")
                    if group_by:
                        path = bar_chart(
                            result.records,
                            group_by,
                            measure,
                            f"{measure} by {group_by}",
                            chart_dir / f"{result.step_id}_bar.png",
                        )
                        charts.append(
                            ChartSpec(
                                kind="bar",
                                title=f"{measure} by {group_by}",
                                x=group_by,
                                y=measure,
                                path=path,
                                step_id=result.step_id,
                            )
                        )
            except Exception:
                # A failed chart must not fail the analysis.
                continue
        return charts

    def _write(self, report: Report) -> str:
        from datetime import datetime

        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        path = self.output_dir / f"report-{_slug(report.question)}-{stamp}.md"
        return write_report(report, path)
