from ai_data_analyst.models import (
    AnalysisPlan,
    AnalysisStep,
    ColumnProfile,
    Finding,
    Report,
    StepKind,
    StepResult,
    TableProfile,
    VerificationIssue,
    VerificationResult,
)


def test_step_kind_values():
    assert StepKind.AGGREGATE.value == "aggregate"
    assert StepKind.TIMESERIES.value == "timeseries"
    assert StepKind.SQL.value == "sql"


def test_analysis_step_round_trip():
    step = AnalysisStep(
        id="s1",
        kind=StepKind.AGGREGATE,
        description="Total revenue",
        params={"table": "sales", "measure": "revenue"},
    )
    restored = AnalysisStep.from_dict(step.to_dict())
    assert restored == step


def test_analysis_plan_round_trip():
    plan = AnalysisPlan(
        question="q",
        steps=[AnalysisStep(id="s1", kind=StepKind.DESCRIBE, description="d")],
        assumptions=["a1"],
    )
    restored = AnalysisPlan.from_dict(plan.to_dict())
    assert restored.question == "q"
    assert len(restored.steps) == 1
    assert restored.assumptions == ["a1"]


def test_table_profile_helpers():
    table = TableProfile(
        name="sales",
        rows=10,
        columns=[
            ColumnProfile(name="revenue", dtype="float64", non_null=10, null_count=0, distinct_count=9),
            ColumnProfile(name="region", dtype="object", non_null=10, null_count=0, distinct_count=4),
        ],
    )
    assert table.column_names() == ["revenue", "region"]
    assert table.numeric_columns() == ["revenue"]


def test_column_profile_to_dict():
    col = ColumnProfile(name="x", dtype="int64", non_null=3, null_count=0, distinct_count=3, mean_value=2.0)
    data = col.to_dict()
    assert data["mean_value"] == 2.0
    assert data["name"] == "x"


def test_step_result_row_count_defaults_to_records():
    result = StepResult(step_id="s1", columns=["a"], records=[{"a": 1}, {"a": 2}], summary="ok")
    assert result.row_count == 2


def test_step_result_explicit_row_count_kept():
    result = StepResult(step_id="s1", columns=["a"], records=[{"a": 1}], summary="ok", row_count=99)
    assert result.row_count == 99


def test_finding_defaults():
    finding = Finding(title="T", text="body")
    assert finding.confidence == "high"
    assert finding.evidence == []
    assert finding.value is None


def test_verification_result_to_dict():
    vr = VerificationResult(
        passed=False,
        issues=[VerificationIssue(severity="error", message="bad", step_id="s1")],
    )
    data = vr.to_dict()
    assert data["passed"] is False
    assert data["issues"][0]["message"] == "bad"


def test_report_to_dict_without_verification():
    report = Report(question="q", summary="s")
    data = report.to_dict()
    assert data["verification"] is None
    assert data["question"] == "q"
    assert data["generated_at"]


def test_report_to_dict_with_verification():
    report = Report(
        question="q",
        summary="s",
        verification=VerificationResult(passed=True),
        key_numbers={"total_revenue": 1.0},
    )
    data = report.to_dict()
    assert data["verification"]["passed"] is True
    assert data["key_numbers"]["total_revenue"] == 1.0
