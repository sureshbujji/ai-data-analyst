"""Question planning for ai-data-analyst.

:class:`RulePlanner` turns a plain-English question into an ordered list of
analysis steps using the dataset schema — no LLM needed, fully
deterministic, and therefore testable. :class:`LLMPlanner` asks a provider
for a plan and falls back to the rule planner whenever the provider's JSON
is unusable, so a bad model answer can never break an analysis.
"""

from __future__ import annotations

import json
import re
from typing import Any

from .models import AnalysisPlan, AnalysisStep, StepKind, TableProfile
from .providers import LLMProvider, ProviderError

_MEASURE_WORDS = ("revenue", "sales", "units", "amount", "price", "profit", "count")
_DIMENSION_WORDS = ("region", "product", "category", "channel")
# Distinct values that imply a dimension even when its name is not stated.
_VALUE_HINTS = {"online": "channel", "retail": "channel"}


def _pick_table(profiles: list[TableProfile]) -> TableProfile:
    if not profiles:
        raise ValueError("no tables available to plan against")
    # Prefer the table that has a revenue-like numeric column.
    for profile in profiles:
        cols = {c.name.lower() for c in profile.columns}
        if "revenue" in cols:
            return profile
    return profiles[0]


def _pick_measure(profile: TableProfile, question: str) -> str:
    q = question.lower()
    numeric = profile.numeric_columns()
    for word in _MEASURE_WORDS:
        if word in q and word in [c.lower() for c in profile.column_names()]:
            return next(c for c in profile.column_names() if c.lower() == word)
    if "revenue" in profile.column_names():
        return "revenue"
    return numeric[0] if numeric else profile.column_names()[0]


def _pick_dimension(profile: TableProfile, question: str) -> str | None:
    q = question.lower()
    cols = [c.lower() for c in profile.column_names()]
    for word in _DIMENSION_WORDS:
        if word in q and word in cols:
            return next(c for c in profile.column_names() if c.lower() == word)
    for hint, dimension in _VALUE_HINTS.items():
        if hint in q and dimension in cols:
            return next(c for c in profile.column_names() if c.lower() == dimension)
    return None


def _pick_date_column(profile: TableProfile) -> str | None:
    for name in profile.column_names():
        if name.lower() in ("date", "timestamp", "created_at", "order_date"):
            return name
    return None


class RulePlanner:
    """Deterministic keyword planner over the dataset schema."""

    def plan(self, question: str, profiles: list[TableProfile]) -> AnalysisPlan:
        table = _pick_table(profiles)
        t = table.name
        measure = _pick_measure(table, question)
        dimension = _pick_dimension(table, question)
        date_col = _pick_date_column(table)
        q = question.lower()
        steps: list[AnalysisStep] = []
        assumptions: list[str] = [f"Analysis runs on table {t!r}."]

        top_match = re.search(r"top\s+(\d+)", q)
        if "correlat" in q or "relationship between" in q:
            numeric = table.numeric_columns()[:4]
            steps.append(
                AnalysisStep(
                    id="s1",
                    kind=StepKind.CORRELATE,
                    description=f"Correlate numeric columns in {t}",
                    params={"table": t, "columns": numeric},
                )
            )
        elif "trend" in q or "over time" in q or "month" in q:
            if date_col is None:
                steps.append(
                    AnalysisStep(
                        id="s1",
                        kind=StepKind.DESCRIBE,
                        description=f"Summarise {t} (no date column for a trend)",
                        params={"table": t},
                    )
                )
                assumptions.append("No date column found, so a time trend is not possible.")
            else:
                steps.append(
                    AnalysisStep(
                        id="s1",
                        kind=StepKind.TIMESERIES,
                        description=f"Monthly {measure} trend in {t}",
                        params={
                            "table": t,
                            "date_col": date_col,
                            "measure": measure,
                            "freq": "M",
                        },
                    )
                )
        elif top_match and dimension:
            n = int(top_match.group(1))
            steps.append(
                AnalysisStep(
                    id="s1",
                    kind=StepKind.TOP_N,
                    description=f"Top {n} {dimension} values by {measure}",
                    params={"table": t, "group_by": dimension, "measure": measure, "n": n},
                )
            )
        elif "compare" in q and dimension:
            steps.append(
                AnalysisStep(
                    id="s1",
                    kind=StepKind.COMPARE,
                    description=f"Compare {measure} across {dimension}",
                    params={"table": t, "group_by": dimension, "measure": measure},
                )
            )
        elif "average" in q or "mean" in q:
            steps.append(
                AnalysisStep(
                    id="s1",
                    kind=StepKind.DESCRIBE,
                    description=f"Descriptive statistics for {t}",
                    params={"table": t},
                )
            )
        elif dimension:
            steps.append(
                AnalysisStep(
                    id="s1",
                    kind=StepKind.AGGREGATE,
                    description=f"Total {measure} by {dimension}",
                    params={
                        "table": t,
                        "group_by": dimension,
                        "measure": measure,
                        "agg": "sum",
                    },
                )
            )
        else:
            steps.append(
                AnalysisStep(
                    id="s1",
                    kind=StepKind.AGGREGATE,
                    description=f"Total {measure} across {t}",
                    params={"table": t, "measure": measure, "agg": "sum"},
                )
            )
            steps.append(
                AnalysisStep(
                    id="s2",
                    kind=StepKind.DESCRIBE,
                    description=f"Descriptive statistics for {t}",
                    params={"table": t},
                )
            )
        return AnalysisPlan(question=question, steps=steps, assumptions=assumptions)


class LLMPlanner:
    """Provider-backed planner with a rule-planner fallback."""

    def __init__(self, provider: LLMProvider, fallback: RulePlanner | None = None) -> None:
        self.provider = provider
        self.fallback = fallback or RulePlanner()

    def plan(self, question: str, profiles: list[TableProfile]) -> AnalysisPlan:
        schema_text = "\n".join(
            f"- {p.name} ({p.rows} rows): {', '.join(p.column_names())}"
            for p in profiles
        )
        prompt = (
            "PLAN the analysis for this question. Reply with JSON only:\n"
            '{"steps": [{"id": "s1", "kind": "aggregate", "description": "...", '
            '"params": {"table": "...", "measure": "..."}}], "assumptions": ["..."]}\n'
            f"Question: {question}\nSchema:\n{schema_text}"
        )
        try:
            raw = self.provider.complete(prompt)
            data: dict[str, Any] = json.loads(raw)
            steps = [AnalysisStep.from_dict(s) for s in data["steps"]]
            if not steps:
                raise ValueError("provider returned an empty plan")
            return AnalysisPlan(
                question=question,
                steps=steps,
                assumptions=list(data.get("assumptions", [])),
            )
        except (ProviderError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            return self.fallback.plan(question, profiles)
