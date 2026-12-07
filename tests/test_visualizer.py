import pytest

from ai_data_analyst.visualizer import (
    ChartError,
    bar_chart,
    hist_chart,
    line_chart,
    scatter_chart,
)

RECORDS = [
    {"region": "East", "revenue": 49085.31},
    {"region": "North", "revenue": 36726.11},
]


def _is_png(path) -> bool:
    return path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_bar_chart_writes_png(tmp_path):
    path = bar_chart(RECORDS, "region", "revenue", "Revenue by region", tmp_path / "bar.png")
    assert _is_png(tmp_path / "bar.png")
    assert path.endswith("bar.png")


def test_line_chart_writes_png(tmp_path):
    rows = [{"date": "2025-01", "revenue": 1.0}, {"date": "2025-02", "revenue": 2.0}]
    line_chart(rows, "date", "revenue", "Trend", tmp_path / "line.png")
    assert _is_png(tmp_path / "line.png")


def test_hist_chart_writes_png(tmp_path):
    hist_chart([1, 2, 2, 3, 3, 3, 4], "Distribution", tmp_path / "hist.png")
    assert _is_png(tmp_path / "hist.png")


def test_scatter_chart_writes_png(tmp_path):
    rows = [{"units": 1, "revenue": 10.0}, {"units": 2, "revenue": 25.0}]
    scatter_chart(rows, "units", "revenue", "Units vs revenue", tmp_path / "scatter.png")
    assert _is_png(tmp_path / "scatter.png")


def test_bar_chart_empty_records_raises(tmp_path):
    with pytest.raises(ChartError):
        bar_chart([], "region", "revenue", "T", tmp_path / "x.png")


def test_bar_chart_missing_column_raises(tmp_path):
    with pytest.raises(ChartError):
        bar_chart(RECORDS, "nope", "revenue", "T", tmp_path / "x.png")


def test_hist_chart_empty_raises(tmp_path):
    with pytest.raises(ChartError):
        hist_chart([], "T", tmp_path / "x.png")


def test_chart_creates_parent_dirs(tmp_path):
    bar_chart(RECORDS, "region", "revenue", "T", tmp_path / "deep" / "nested" / "bar.png")
    assert _is_png(tmp_path / "deep" / "nested" / "bar.png")
