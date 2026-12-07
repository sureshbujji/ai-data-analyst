import pandas as pd

from ai_data_analyst.connectors import Catalog
from ai_data_analyst.executor import Executor
from ai_data_analyst.models import (
    AnalysisPlan,
    AnalysisStep,
    Finding,
    Report,
    StepKind,
    StepResult,
)
from ai_data_analyst.planner import RulePlanner
from ai_data_analyst.verifier import verify_report, verify_results


def test_verify_good_aggregate_passes(catalog):
    plan = RulePlanner().plan("Which region brings in the most revenue?", catalog.profile())
    results = [Executor(catalog).execute(s) for s in plan.steps]
    verification = verify_results(results, plan, catalog)
    assert verification.passed
    assert verification.issues == []


def test_verify_detects_wrong_total(catalog):
    plan = AnalysisPlan(
        question="q",
        steps=[
            AnalysisStep(
                id="s1", kind=StepKind.AGGREGATE, description="d",
                params={"table": "sales", "measure": "revenue", "agg": "sum"},
            )
        ],
    )
    result = StepResult(
        step_id="s1", columns=["metric", "revenue"],
        records=[{"metric": "total", "revenue": 1.0}],
        summary="tampered",
    )
    verification = verify_results([result], plan, catalog)
    assert not verification.passed
    assert any(i.severity == "error" for i in verification.issues)


def test_verify_empty_result_is_error(catalog):
    plan = AnalysisPlan(
        question="q",
        steps=[
            AnalysisStep(
                id="s1", kind=StepKind.AGGREGATE, description="d",
                params={"table": "sales", "measure": "revenue", "agg": "sum"},
            )
        ],
    )
    result = StepResult(step_id="s1", columns=["metric", "revenue"], records=[], summary="empty")
    verification = verify_results([result], plan, catalog)
    assert not verification.passed


def test_verify_top_n_ordering(catalog):
    plan = AnalysisPlan(
        question="q",
        steps=[
            AnalysisStep(
                id="s1", kind=StepKind.TOP_N, description="d",
                params={"table": "sales", "group_by": "product", "measure": "revenue", "n": 2},
            )
        ],
    )
    result = StepResult(
        step_id="s1", columns=["product", "revenue"],
        records=[
            {"product": "Widget A", "revenue": 10.0},
            {"product": "Gadget Y", "revenue": 999.0},
        ],
        summary="unsorted",
    )
    verification = verify_results([result], plan, catalog)
    assert not verification.passed


def test_verify_nulls_warn_but_pass(catalog):
    cat = Catalog()
    cat.load_dataframe(
        "t", pd.DataFrame({"region": ["A", "B"], "revenue": [10.0, None]})
    )
    plan = AnalysisPlan(
        question="q",
        steps=[
            AnalysisStep(
                id="s1", kind=StepKind.AGGREGATE, description="d",
                params={"table": "t", "measure": "revenue", "agg": "sum", "group_by": "region"},
            )
        ],
    )
    results = [Executor(cat).execute(s) for s in plan.steps]
    verification = verify_results(results, plan, cat)
    assert verification.passed
    assert any("NULL" in i.message for i in verification.issues)
    cat.close()


def test_verify_unknown_step_warns(catalog):
    plan = AnalysisPlan(question="q", steps=[])
    result = StepResult(step_id="s9", columns=["a"], records=[{"a": 1}], summary="x")
    verification = verify_results([result], plan, catalog)
    assert verification.passed
    assert any("unknown step" in i.message for i in verification.issues)


def test_verify_report_matches():
    report = Report(
        question="q", summary="s",
        key_numbers={"total_revenue": 100.0},
        findings=[Finding(title="T", text="t", value=100.0, value_label="total_revenue")],
    )
    assert verify_report(report).passed


def test_verify_report_mismatch():
    report = Report(
        question="q", summary="s",
        key_numbers={"total_revenue": 100.0},
        findings=[Finding(title="T", text="t", value=999.0, value_label="total_revenue")],
    )
    assert not verify_report(report).passed
