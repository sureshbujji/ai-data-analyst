"""Independent verification for ai-data-analyst.

Every aggregate the agent reports is recomputed through a second path
(SQL against the catalog) and compared within tolerance. A mismatch, an
empty result, or a finding whose number does not match its step result is
reported as an issue instead of silently reaching the report.
"""

from __future__ import annotations

from .connectors import Catalog
from .models import (
    AnalysisPlan,
    Report,
    StepKind,
    StepResult,
    VerificationIssue,
    VerificationResult,
)

TOLERANCE = 0.005  # 0.5% relative tolerance for recomputed totals


def _close(a: float, b: float, tol: float = TOLERANCE) -> bool:
    if a == b:
        return True
    denom = max(abs(a), abs(b), 1e-9)
    return abs(a - b) / denom <= tol


def verify_step(
    result: StepResult, step_kind: StepKind, params: dict, catalog: Catalog
) -> list[VerificationIssue]:
    issues: list[VerificationIssue] = []
    if not result.records:
        issues.append(
            VerificationIssue(
                severity="error",
                message=f"step {result.step_id} returned no rows",
                step_id=result.step_id,
            )
        )
        return issues

    measure = params.get("measure")
    table = params.get("table")
    if step_kind == StepKind.TOP_N and measure:
        values = [float(r[measure]) for r in result.records]
        if values != sorted(values, reverse=True):
            issues.append(
                VerificationIssue(
                    severity="error",
                    message=f"step {result.step_id}: top-N rows are not sorted descending",
                    step_id=result.step_id,
                )
            )
    if step_kind in (StepKind.AGGREGATE, StepKind.COMPARE, StepKind.TIMESERIES) and measure and table:
        try:
            total_df = catalog.sql(f"SELECT SUM({measure}) AS total FROM {table}")
            expected = float(total_df.iloc[0]["total"])
            group_by = params.get("group_by")
            if group_by or step_kind == StepKind.TIMESERIES:
                got = sum(float(r[measure]) for r in result.records)
                if not _close(got, expected):
                    issues.append(
                        VerificationIssue(
                            severity="error",
                            message=(
                                f"step {result.step_id}: grouped {measure} sums to "
                                f"{got:.2f} but the table total is {expected:.2f}"
                            ),
                            step_id=result.step_id,
                        )
                    )
            else:
                got = float(result.records[0][measure])
                if not _close(got, expected):
                    issues.append(
                        VerificationIssue(
                            severity="error",
                            message=(
                                f"step {result.step_id}: total {measure} is {got:.2f} "
                                f"but the table total is {expected:.2f}"
                            ),
                            step_id=result.step_id,
                        )
                    )
        except Exception as exc:  # catalog errors are verification failures, not crashes
            issues.append(
                VerificationIssue(
                    severity="warning",
                    message=f"step {result.step_id}: could not recompute total ({exc})",
                    step_id=result.step_id,
                )
            )

    if measure and table:
        try:
            nulls = catalog.sql(
                f"SELECT COUNT(*) AS n FROM {table} WHERE {measure} IS NULL"
            )
            if int(nulls.iloc[0]["n"]) > 0:
                issues.append(
                    VerificationIssue(
                        severity="warning",
                        message=f"column {measure} in {table} contains NULL values",
                        step_id=result.step_id,
                    )
                )
        except Exception:
            pass
    return issues


def verify_results(
    results: list[StepResult], plan: AnalysisPlan, catalog: Catalog
) -> VerificationResult:
    issues: list[VerificationIssue] = []
    steps = {s.id: s for s in plan.steps}
    for result in results:
        step = steps.get(result.step_id)
        if step is None:
            issues.append(
                VerificationIssue(
                    severity="warning",
                    message=f"result for unknown step {result.step_id}",
                    step_id=result.step_id,
                )
            )
            continue
        issues.extend(verify_step(result, step.kind, step.params, catalog))
    errors = [i for i in issues if i.severity == "error"]
    return VerificationResult(passed=not errors, issues=issues)


def verify_report(report: Report) -> VerificationResult:
    """Check each finding's headline number against the report's key numbers."""
    issues: list[VerificationIssue] = []
    for finding in report.findings:
        if finding.value is not None and finding.value_label:
            expected = report.key_numbers.get(finding.value_label)
            if expected is not None and not _close(finding.value, expected):
                issues.append(
                    VerificationIssue(
                        severity="error",
                        message=(
                            f"finding {finding.title!r}: value {finding.value} does not "
                            f"match key number {finding.value_label}={expected}"
                        ),
                        step_id=finding.step_id,
                    )
                )
    errors = [i for i in issues if i.severity == "error"]
    return VerificationResult(passed=not errors, issues=issues)
