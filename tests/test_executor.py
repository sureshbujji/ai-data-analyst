import pytest

from ai_data_analyst.executor import Executor, ExecutorError
from ai_data_analyst.models import AnalysisStep, StepKind


def _step(step_id, kind, **params):
    return AnalysisStep(id=step_id, kind=kind, description="test", params=params)


def test_aggregate_total(catalog):
    result = Executor(catalog).execute(
        _step("s1", StepKind.AGGREGATE, table="sales", measure="revenue", agg="sum")
    )
    assert abs(float(result.records[0]["revenue"]) - 157009.42) < 0.01
    assert result.summary.startswith("sum of revenue")


def test_aggregate_by_region(catalog):
    result = Executor(catalog).execute(
        _step("s1", StepKind.AGGREGATE, table="sales", measure="revenue", agg="sum", group_by="region")
    )
    by_region = {r["region"]: r["revenue"] for r in result.records}
    assert abs(by_region["East"] - 49085.31) < 0.01
    assert len(result.records) == 4


def test_aggregate_mean(catalog):
    result = Executor(catalog).execute(
        _step("s1", StepKind.AGGREGATE, table="sales", measure="revenue", agg="mean")
    )
    assert abs(float(result.records[0]["revenue"]) - 654.21) < 0.01


def test_aggregate_count(catalog):
    result = Executor(catalog).execute(
        _step("s1", StepKind.AGGREGATE, table="sales", measure="units", agg="count")
    )
    assert int(result.records[0]["units"]) == 240


def test_aggregate_unknown_agg_raises(catalog):
    with pytest.raises(ExecutorError):
        Executor(catalog).execute(
            _step("s1", StepKind.AGGREGATE, table="sales", measure="revenue", agg="median")
        )


def test_aggregate_missing_column_raises(catalog):
    with pytest.raises(ExecutorError):
        Executor(catalog).execute(
            _step("s1", StepKind.AGGREGATE, table="sales", measure="nope", agg="sum")
        )


def test_describe_mean_revenue(catalog):
    result = Executor(catalog).execute(_step("s1", StepKind.DESCRIBE, table="sales"))
    revenue_row = next(r for r in result.records if r["index"] == "revenue")
    assert abs(revenue_row["mean"] - 654.21) < 0.01
    assert revenue_row["count"] == 240


def test_timeseries_monthly(catalog):
    result = Executor(catalog).execute(
        _step("s1", StepKind.TIMESERIES, table="sales", date_col="date", measure="revenue", freq="M")
    )
    assert len(result.records) == 12
    months = {r["date"]: r["revenue"] for r in result.records}
    assert abs(months["2025-10"] - 18933.54) < 0.01


def test_top_n_ordering(catalog):
    result = Executor(catalog).execute(
        _step("s1", StepKind.TOP_N, table="sales", group_by="product", measure="revenue", n=3)
    )
    assert len(result.records) == 3
    assert result.records[0]["product"] == "Gadget Y"
    values = [r["revenue"] for r in result.records]
    assert values == sorted(values, reverse=True)


def test_compare_channels(catalog):
    result = Executor(catalog).execute(
        _step("s1", StepKind.COMPARE, table="sales", group_by="channel", measure="revenue")
    )
    by_channel = {r["channel"]: r["revenue"] for r in result.records}
    assert abs(by_channel["Online"] - 73922.01) < 0.01
    assert abs(by_channel["Retail"] - 83087.41) < 0.01


def test_correlate(catalog):
    result = Executor(catalog).execute(
        _step("s1", StepKind.CORRELATE, table="sales", columns=["units", "revenue"])
    )
    assert len(result.records) == 2
    units_row = next(r for r in result.records if r["index"] == "units")
    assert abs(units_row["revenue"] - 0.5853) < 0.001


def test_sql_step(catalog):
    result = Executor(catalog).execute(
        _step("s1", StepKind.SQL, query="SELECT COUNT(*) AS n FROM sales")
    )
    assert int(result.records[0]["n"]) == 240
    assert result.query is not None


def test_sql_step_rejects_write(catalog):
    with pytest.raises(Exception):
        Executor(catalog).execute(
            _step("s1", StepKind.SQL, query="DELETE FROM sales")
        )


def test_unknown_kind_raises(catalog):
    step = AnalysisStep(id="s1", kind=StepKind.AGGREGATE, description="x")
    step.kind = "nope"  # type: ignore[assignment]
    with pytest.raises(ExecutorError):
        Executor(catalog).execute(step)
