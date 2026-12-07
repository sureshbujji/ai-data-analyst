"""Core data models for ai-data-analyst.

Plain dataclasses with ``to_dict`` round-trips so plans, results, findings
and reports can be persisted as JSON and reloaded without pandas.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


class StepKind(str, Enum):
    SQL = "sql"
    AGGREGATE = "aggregate"
    DESCRIBE = "describe"
    TIMESERIES = "timeseries"
    CORRELATE = "correlate"
    TOP_N = "top_n"
    COMPARE = "compare"


@dataclass
class ColumnProfile:
    name: str
    dtype: str
    non_null: int
    null_count: int
    distinct_count: int
    min_value: Any = None
    max_value: Any = None
    mean_value: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "dtype": self.dtype,
            "non_null": self.non_null,
            "null_count": self.null_count,
            "distinct_count": self.distinct_count,
            "min_value": self.min_value,
            "max_value": self.max_value,
            "mean_value": self.mean_value,
        }


@dataclass
class TableProfile:
    name: str
    rows: int
    columns: list[ColumnProfile] = field(default_factory=list)

    def column_names(self) -> list[str]:
        return [c.name for c in self.columns]

    def numeric_columns(self) -> list[str]:
        return [
            c.name
            for c in self.columns
            if c.dtype in ("int64", "float64", "int32", "float32")
        ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "rows": self.rows,
            "columns": [c.to_dict() for c in self.columns],
        }


@dataclass
class AnalysisStep:
    id: str
    kind: StepKind
    description: str
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind.value,
            "description": self.description,
            "params": self.params,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AnalysisStep":
        return cls(
            id=data["id"],
            kind=StepKind(data["kind"]),
            description=data["description"],
            params=data.get("params", {}),
        )


@dataclass
class AnalysisPlan:
    question: str
    steps: list[AnalysisStep] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "steps": [s.to_dict() for s in self.steps],
            "assumptions": self.assumptions,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AnalysisPlan":
        return cls(
            question=data["question"],
            steps=[AnalysisStep.from_dict(s) for s in data.get("steps", [])],
            assumptions=data.get("assumptions", []),
        )


@dataclass
class StepResult:
    step_id: str
    columns: list[str]
    records: list[dict[str, Any]]
    summary: str
    row_count: int = 0
    query: str | None = None

    def __post_init__(self) -> None:
        if self.row_count == 0:
            self.row_count = len(self.records)

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "columns": self.columns,
            "records": self.records,
            "summary": self.summary,
            "row_count": self.row_count,
            "query": self.query,
        }


@dataclass
class VerificationIssue:
    severity: str  # "error" | "warning"
    message: str
    step_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"severity": self.severity, "message": self.message, "step_id": self.step_id}


@dataclass
class VerificationResult:
    passed: bool
    issues: list[VerificationIssue] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"passed": self.passed, "issues": [i.to_dict() for i in self.issues]}


@dataclass
class ChartSpec:
    kind: str  # "bar" | "line" | "hist" | "scatter"
    title: str
    x: str
    y: str | None
    path: str
    step_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "title": self.title,
            "x": self.x,
            "y": self.y,
            "path": self.path,
            "step_id": self.step_id,
        }


@dataclass
class Finding:
    title: str
    text: str
    evidence: list[str] = field(default_factory=list)
    confidence: str = "high"  # "high" | "medium" | "low"
    step_id: str | None = None
    value: float | None = None
    value_label: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "text": self.text,
            "evidence": self.evidence,
            "confidence": self.confidence,
            "step_id": self.step_id,
            "value": self.value,
            "value_label": self.value_label,
        }


@dataclass
class Report:
    question: str
    summary: str
    findings: list[Finding] = field(default_factory=list)
    charts: list[ChartSpec] = field(default_factory=list)
    tables: list[StepResult] = field(default_factory=list)
    key_numbers: dict[str, float] = field(default_factory=dict)
    caveats: list[str] = field(default_factory=list)
    verification: VerificationResult | None = None
    plan: AnalysisPlan | None = None
    generated_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    markdown_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "summary": self.summary,
            "findings": [f.to_dict() for f in self.findings],
            "charts": [c.to_dict() for c in self.charts],
            "tables": [t.to_dict() for t in self.tables],
            "key_numbers": self.key_numbers,
            "caveats": self.caveats,
            "verification": self.verification.to_dict() if self.verification else None,
            "plan": self.plan.to_dict() if self.plan else None,
            "generated_at": self.generated_at,
            "markdown_path": self.markdown_path,
        }
