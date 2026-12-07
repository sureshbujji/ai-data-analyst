"""Markdown report rendering for ai-data-analyst."""

from __future__ import annotations

from pathlib import Path

from .models import Report, StepResult


def markdown_table(columns: list[str], records: list[dict], limit: int = 50) -> str:
    if not records:
        return "_No rows._"
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    lines = [header, separator]
    for record in records[:limit]:
        cells = [str(record.get(col, "")) for col in columns]
        lines.append("| " + " | ".join(cells) + " |")
    if len(records) > limit:
        lines.append(f"\n_Showing {limit} of {len(records)} rows._")
    return "\n".join(lines)


def render_markdown(report: Report) -> str:
    parts: list[str] = []
    parts.append(f"# Data Analysis: {report.question}")
    parts.append("")
    parts.append(f"_Generated {report.generated_at}_")
    parts.append("")
    if report.verification is not None:
        status = "passed" if report.verification.passed else "FAILED"
        parts.append(f"**Verification: {status}**")
        for issue in report.verification.issues:
            parts.append(f"- [{issue.severity}] {issue.message}")
        parts.append("")
    parts.append("## Summary")
    parts.append("")
    parts.append(report.summary)
    parts.append("")
    if report.key_numbers:
        parts.append("## Key numbers")
        parts.append("")
        for key, value in report.key_numbers.items():
            parts.append(f"- **{key}**: {value}")
        parts.append("")
    if report.findings:
        parts.append("## Findings")
        parts.append("")
        for i, finding in enumerate(report.findings, 1):
            parts.append(f"### {i}. {finding.title}")
            parts.append("")
            parts.append(finding.text)
            parts.append("")
            for item in finding.evidence:
                parts.append(f"- {item}")
            parts.append(f"\n_Confidence: {finding.confidence}_")
            parts.append("")
    if report.charts:
        parts.append("## Charts")
        parts.append("")
        for chart in report.charts:
            rel = Path(chart.path).name
            parts.append(f"![{chart.title}](charts/{rel})")
            parts.append("")
    if report.tables:
        parts.append("## Data")
        parts.append("")
        for table in report.tables:
            parts.append(f"### {table.step_id}: {table.summary}")
            parts.append("")
            parts.append(markdown_table(table.columns, table.records))
            if table.query:
                parts.append("")
                parts.append(f"```sql\n{table.query}\n```")
            parts.append("")
    if report.plan is not None:
        parts.append("## Method")
        parts.append("")
        for step in report.plan.steps:
            parts.append(f"- **{step.id}** ({step.kind.value}): {step.description}")
        for assumption in report.plan.assumptions:
            parts.append(f"- Assumption: {assumption}")
        parts.append("")
    if report.caveats:
        parts.append("## Caveats")
        parts.append("")
        for caveat in report.caveats:
            parts.append(f"- {caveat}")
        parts.append("")
    return "\n".join(parts)


def write_report(report: Report, path: str | Path) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_markdown(report), encoding="utf-8")
    return str(path)
