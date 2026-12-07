import pytest

from ai_data_analyst.models import StepKind
from ai_data_analyst.planner import LLMPlanner, RulePlanner
from ai_data_analyst.providers import ProviderError, StubProvider


def _plan(catalog, question):
    return RulePlanner().plan(question, catalog.profile())


def test_total_revenue_plan(catalog):
    plan = _plan(catalog, "What is our total revenue?")
    kinds = [s.kind for s in plan.steps]
    assert StepKind.AGGREGATE in kinds
    assert StepKind.DESCRIBE in kinds
    assert plan.steps[0].params["measure"] == "revenue"


def test_group_by_region_plan(catalog):
    plan = _plan(catalog, "Which region brings in the most revenue?")
    step = plan.steps[0]
    assert step.kind == StepKind.AGGREGATE
    assert step.params["group_by"] == "region"


def test_top_n_plan(catalog):
    plan = _plan(catalog, "What are the top 3 products by revenue?")
    step = plan.steps[0]
    assert step.kind == StepKind.TOP_N
    assert step.params["n"] == 3
    assert step.params["group_by"] == "product"


def test_trend_plan(catalog):
    plan = _plan(catalog, "How does revenue trend month by month?")
    step = plan.steps[0]
    assert step.kind == StepKind.TIMESERIES
    assert step.params["date_col"] == "date"
    assert step.params["freq"] == "M"


def test_compare_plan_with_value_hints(catalog):
    plan = _plan(catalog, "Compare Online vs Retail revenue")
    step = plan.steps[0]
    assert step.kind == StepKind.COMPARE
    assert step.params["group_by"] == "channel"


def test_average_plan(catalog):
    plan = _plan(catalog, "What is the average order value?")
    assert plan.steps[0].kind == StepKind.DESCRIBE


def test_correlate_plan(catalog):
    plan = _plan(catalog, "What is the correlation between units and revenue?")
    assert plan.steps[0].kind == StepKind.CORRELATE
    assert "units" in plan.steps[0].params["columns"]
    assert "revenue" in plan.steps[0].params["columns"]


def test_plan_with_no_tables_raises():
    with pytest.raises(ValueError):
        RulePlanner().plan("anything", [])


def test_plan_carries_assumptions(catalog):
    plan = _plan(catalog, "What is our total revenue?")
    assert plan.assumptions


def test_llm_planner_uses_provider_plan(catalog):
    provider = StubProvider(
        plan_json='{"steps": [{"id": "s1", "kind": "aggregate", "description": "x", '
        '"params": {"table": "sales", "measure": "revenue", "agg": "sum"}}], '
        '"assumptions": ["from llm"]}'
    )
    plan = LLMPlanner(provider).plan("What is our total revenue?", catalog.profile())
    assert len(plan.steps) == 1
    assert plan.assumptions == ["from llm"]


def test_llm_planner_falls_back_on_bad_json(catalog):
    provider = StubProvider(plan_json="not json at all")
    plan = LLMPlanner(provider).plan("What is our total revenue?", catalog.profile())
    assert plan.steps[0].kind == StepKind.AGGREGATE


def test_llm_planner_falls_back_on_provider_error(catalog):
    class Broken:
        def complete(self, prompt, *, system=""):
            raise ProviderError("down")

    plan = LLMPlanner(Broken()).plan("Which region brings in the most revenue?", catalog.profile())
    assert plan.steps[0].kind == StepKind.AGGREGATE
    assert plan.steps[0].params["group_by"] == "region"


def test_llm_planner_falls_back_on_empty_plan(catalog):
    provider = StubProvider(plan_json='{"steps": [], "assumptions": []}')
    plan = LLMPlanner(provider).plan("What is our total revenue?", catalog.profile())
    assert plan.steps
