"""Step execution for ai-data-analyst.

Each planned step runs against the :class:`Catalog` and returns a
:class:`StepResult` with plain-Python records, so downstream code (verify,
visualise, report) never touches pandas directly. Aggregations are computed
with pandas; SQL steps go through the catalog's guarded query path.
"""

from __future__ import annotations

import pandas as pd

from .connectors import Catalog
from .models import AnalysisStep, StepKind, StepResult


class ExecutorError(Exception):
    """Raised when a step cannot run (bad params, missing columns, ...)."""


def _records(df: pd.DataFrame) -> tuple[list[str], list[dict]]:
    df = df.reset_index(drop=True)
    columns = [str(c) for c in df.columns]
    records = []
    for row in df.to_dict(orient="records"):
        records.append({str(k): _jsonable(v) for k, v in row.items()})
    return columns, records


def _jsonable(value):
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


class Executor:
    def __init__(self, catalog: Catalog) -> None:
        self.catalog = catalog

    def execute(self, step: AnalysisStep) -> StepResult:
        handler = {
            StepKind.SQL: self._sql,
            StepKind.AGGREGATE: self._aggregate,
            StepKind.DESCRIBE: self._describe,
            StepKind.TIMESERIES: self._timeseries,
            StepKind.CORRELATE: self._correlate,
            StepKind.TOP_N: self._top_n,
            StepKind.COMPARE: self._compare,
        }.get(step.kind)
        if handler is None:
            raise ExecutorError(f"unsupported step kind: {step.kind}")
        return handler(step)

    # -- handlers --------------------------------------------------------
    def _sql(self, step: AnalysisStep) -> StepResult:
        query = step.params.get("query", "")
        df = self.catalog.sql(query)
        columns, records = _records(df)
        return StepResult(
            step_id=step.id,
            columns=columns,
            records=records,
            summary=f"SQL returned {len(df)} rows.",
            query=query,
        )

    def _aggregate(self, step: AnalysisStep) -> StepResult:
        p = step.params
        df = self.catalog.table(p["table"])
        measure = p["measure"]
        agg = p.get("agg", "sum")
        group_by = p.get("group_by")
        if measure not in df.columns:
            raise ExecutorError(f"measure column not found: {measure!r}")
        if group_by and group_by not in df.columns:
            raise ExecutorError(f"group column not found: {group_by!r}")
        if agg == "sum":
            result = df.groupby(group_by)[measure].sum() if group_by else pd.Series({"total": df[measure].sum()})
        elif agg == "mean":
            result = df.groupby(group_by)[measure].mean() if group_by else pd.Series({"mean": df[measure].mean()})
        elif agg == "count":
            result = df.groupby(group_by).size() if group_by else pd.Series({"count": len(df)})
        else:
            raise ExecutorError(f"unsupported aggregation: {agg!r}")
        out = result.reset_index()
        out.columns = [group_by or "metric", measure] if group_by else ["metric", measure]
        out[measure] = out[measure].round(2)
        columns, records = _records(out)
        label = f" by {group_by}" if group_by else ""
        return StepResult(
            step_id=step.id,
            columns=columns,
            records=records,
            summary=f"{agg} of {measure}{label}: {len(out)} group(s).",
        )

    def _describe(self, step: AnalysisStep) -> StepResult:
        df = self.catalog.table(step.params["table"])
        rows: list[dict] = []
        for col in df.columns:
            series = df[col]
            row: dict = {"index": str(col), "count": int(series.notna().sum())}
            if pd.api.types.is_numeric_dtype(series):
                row.update(
                    {
                        "mean": round(float(series.mean()), 2),
                        "std": round(float(series.std()), 2),
                        "min": _jsonable(series.min()),
                        "25%": round(float(series.quantile(0.25)), 2),
                        "50%": round(float(series.quantile(0.5)), 2),
                        "75%": round(float(series.quantile(0.75)), 2),
                        "max": _jsonable(series.max()),
                    }
                )
            else:
                row.update(
                    {"mean": None, "std": None, "min": None, "25%": None,
                     "50%": None, "75%": None, "max": None}
                )
            rows.append(row)
        columns = ["index", "count", "mean", "std", "min", "25%", "50%", "75%", "max"]
        return StepResult(
            step_id=step.id,
            columns=columns,
            records=rows,
            summary=f"Descriptive statistics for {len(df)} rows.",
        )

    def _timeseries(self, step: AnalysisStep) -> StepResult:
        p = step.params
        df = self.catalog.table(p["table"]).copy()
        date_col, measure = p["date_col"], p["measure"]
        if date_col not in df.columns or measure not in df.columns:
            raise ExecutorError(f"missing columns for timeseries: {date_col!r}, {measure!r}")
        df[date_col] = pd.to_datetime(df[date_col])
        freq = p.get("freq", "M")
        series = df.set_index(date_col).resample(freq)[measure].sum().round(2)
        out = series.reset_index()
        out.columns = [date_col, measure]
        out[date_col] = out[date_col].dt.strftime("%Y-%m")
        columns, records = _records(out)
        return StepResult(
            step_id=step.id,
            columns=columns,
            records=records,
            summary=f"{measure} by {freq} period: {len(out)} periods.",
        )

    def _correlate(self, step: AnalysisStep) -> StepResult:
        p = step.params
        df = self.catalog.table(p["table"])
        cols = [c for c in p.get("columns", []) if c in df.columns]
        numeric = df[cols].select_dtypes(include="number")
        if numeric.shape[1] < 2:
            raise ExecutorError("correlation needs at least two numeric columns")
        corr = numeric.corr().round(4).reset_index()
        corr.columns = [str(c) for c in corr.columns]
        columns, records = _records(corr)
        return StepResult(
            step_id=step.id,
            columns=columns,
            records=records,
            summary=f"Correlation matrix over {numeric.shape[1]} numeric columns.",
        )

    def _top_n(self, step: AnalysisStep) -> StepResult:
        p = step.params
        df = self.catalog.table(p["table"])
        group_by, measure, n = p["group_by"], p["measure"], int(p.get("n", 5))
        if group_by not in df.columns or measure not in df.columns:
            raise ExecutorError(f"missing columns for top_n: {group_by!r}, {measure!r}")
        out = (
            df.groupby(group_by)[measure]
            .sum()
            .sort_values(ascending=False)
            .head(n)
            .reset_index()
        )
        out.columns = [group_by, measure]
        out[measure] = out[measure].round(2)
        columns, records = _records(out)
        return StepResult(
            step_id=step.id,
            columns=columns,
            records=records,
            summary=f"Top {n} {group_by} by {measure}.",
        )

    def _compare(self, step: AnalysisStep) -> StepResult:
        p = step.params
        df = self.catalog.table(p["table"])
        group_by, measure = p["group_by"], p["measure"]
        if group_by not in df.columns or measure not in df.columns:
            raise ExecutorError(f"missing columns for compare: {group_by!r}, {measure!r}")
        out = df.groupby(group_by)[measure].sum().reset_index()
        out.columns = [group_by, measure]
        out[measure] = out[measure].round(2)
        columns, records = _records(out)
        return StepResult(
            step_id=step.id,
            columns=columns,
            records=records,
            summary=f"{measure} compared across {group_by} ({len(out)} groups).",
        )
