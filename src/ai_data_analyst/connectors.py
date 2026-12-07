"""Data connectors for ai-data-analyst.

Every source is loaded into one in-memory SQLite database owned by
:class:`Catalog`, so analysis steps run the same SQL regardless of whether
the data came from CSV files or a SQLite database. Profiling is done with
pandas; SQL execution is guarded to read-only ``SELECT``/``WITH`` queries
with an automatic row cap.
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

import pandas as pd

from .models import ColumnProfile, TableProfile

_FORBIDDEN_SQL = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|truncate|attach|detach|vacuum|pragma)\b",
    re.IGNORECASE,
)
_STATEMENT_SPLIT = re.compile(r";\s*\S")


class ConnectorError(Exception):
    """Raised for unreadable sources or rejected queries."""


def _profile_frame(name: str, df: pd.DataFrame) -> TableProfile:
    columns: list[ColumnProfile] = []
    for col in df.columns:
        series = df[col]
        numeric = pd.api.types.is_numeric_dtype(series)
        col_min = col_max = mean = None
        if numeric and len(series.dropna()) > 0:
            col_min = _jsonable(series.min())
            col_max = _jsonable(series.max())
            mean = float(series.mean())
        elif len(series.dropna()) > 0:
            col_min = _jsonable(series.min())
            col_max = _jsonable(series.max())
        columns.append(
            ColumnProfile(
                name=str(col),
                dtype=str(series.dtype),
                non_null=int(series.notna().sum()),
                null_count=int(series.isna().sum()),
                distinct_count=int(series.nunique(dropna=True)),
                min_value=col_min,
                max_value=col_max,
                mean_value=mean,
            )
        )
    return TableProfile(name=name, rows=len(df), columns=columns)


def _jsonable(value):
    """Convert numpy/pandas scalars to plain JSON-safe Python values."""
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


class Catalog:
    """Unified read-only view over CSV/SQLite sources backed by SQLite."""

    def __init__(self, max_rows: int = 1000) -> None:
        self.max_rows = max_rows
        self._conn = sqlite3.connect(":memory:")
        self._conn.row_factory = sqlite3.Row
        self._tables: dict[str, pd.DataFrame] = {}

    # -- loading ---------------------------------------------------------
    def load_csv(self, path: str | Path, table: str | None = None) -> str:
        path = Path(path)
        if not path.exists():
            raise ConnectorError(f"CSV file not found: {path}")
        name = table or path.stem
        try:
            df = pd.read_csv(path)
        except Exception as exc:
            raise ConnectorError(f"could not read CSV {path}: {exc}") from exc
        self._register(name, df)
        return name

    def load_sqlite(self, path: str | Path) -> list[str]:
        path = Path(path)
        if not path.exists():
            raise ConnectorError(f"SQLite file not found: {path}")
        src = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            names = [
                row[0]
                for row in src.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            ]
            loaded = []
            for name in names:
                df = pd.read_sql_query(f'SELECT * FROM "{name}"', src)
                self._register(name, df)
                loaded.append(name)
            return loaded
        finally:
            src.close()

    def load_dataframe(self, name: str, df: pd.DataFrame) -> str:
        self._register(name, df)
        return name

    def _register(self, name: str, df: pd.DataFrame) -> None:
        if name in self._tables:
            raise ConnectorError(f"table already loaded: {name!r}")
        df.to_sql(name, self._conn, index=False, if_exists="replace")
        self._tables[name] = df

    # -- introspection ---------------------------------------------------
    def tables(self) -> list[str]:
        return sorted(self._tables)

    def table(self, name: str) -> pd.DataFrame:
        if name not in self._tables:
            raise ConnectorError(f"unknown table: {name!r}")
        return self._tables[name].copy()

    def profile(self) -> list[TableProfile]:
        return [_profile_frame(name, df) for name, df in sorted(self._tables.items())]

    def schema(self) -> dict[str, list[str]]:
        return {name: list(df.columns) for name, df in sorted(self._tables.items())}

    # -- querying --------------------------------------------------------
    def sql(self, query: str) -> pd.DataFrame:
        """Run a guarded read-only query; result capped at ``max_rows``."""
        cleaned = query.strip().rstrip(";").strip()
        if not cleaned:
            raise ConnectorError("empty query")
        if _FORBIDDEN_SQL.search(cleaned):
            raise ConnectorError("only SELECT/WITH queries are allowed")
        if not re.match(r"(?i)^(select|with)\b", cleaned):
            raise ConnectorError("only SELECT/WITH queries are allowed")
        if _STATEMENT_SPLIT.search(cleaned):
            raise ConnectorError("multiple statements are not allowed")
        if not re.search(r"(?i)\blimit\b", cleaned):
            cleaned = f"SELECT * FROM ({cleaned}) LIMIT {self.max_rows}"
        try:
            return pd.read_sql_query(cleaned, self._conn)
        except Exception as exc:
            raise ConnectorError(f"query failed: {exc}") from exc

    def close(self) -> None:
        self._conn.close()
