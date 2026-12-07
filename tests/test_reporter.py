from ai_data_analyst.models import (
    Finding,
    Report,
    StepResult,
    VerificationResult,
)
from ai_data_analyst.reporter import markdown_table, render_markdown, write_report


def test_markdown_table():
    table = markdown_table(["a", "b"], [{"a": 1, "b": "x"}, {"a": 2, "b": "y"}])
    assert "| a | b |" in table
    assert "| 1 | x |" in table
    assert "| --- | --- |" in table


def test_markdown_table_empty():
    assert markdown_table(["a"], []) == "_No rows._"


def test_markdown_table_limits_rows():
    records = [{"a": i} for i in range(60)]
    table = markdown_table(["a"], records, limit=5)
    assert "Showing 5 of 60 rows" in table


def test_render_markdown_sections():
    report = Report(
        question="What is total revenue?",
        summary="Total revenue is 157,009.42.",
        findings=[Finding(title="Total revenue", text="Total revenue is 157,009.42.", evidence=["SUM = 157,009.42"])],
        key_numbers={"total_revenue": 157009.42},
        caveats=["Assumption: table sales."],
        verification=VerificationResult(passed=True),
    )
    text = render_markdown(report)
    assert "# Data Analysis: What is total revenue?" in text
    assert "## Summary" in text
    assert "## Key numbers" in text
    assert "**total_revenue**: 157009.42" in text
    assert "## Findings" in text
    assert "Verification: passed" in text
    assert "## Caveats" in text


def test_render_markdown_failed_verification():
    report = Report(
        question="q", summary="s",
        verification=VerificationResult(passed=False, issues=[]),
    )
    assert "Verification: FAILED" in render_markdown(report)


def test_render_markdown_includes_tables():
    report = Report(
        question="q", summary="s",
        tables=[
            StepResult(
                step_id="s1", columns=["region", "revenue"],
                records=[{"region": "East", "revenue": 1.0}],
                summary="by region", query="SELECT 1",
            )
        ],
    )
    text = render_markdown(report)
    assert "## Data" in text
    assert "| East | 1.0 |" in text
    assert "```sql" in text


def test_write_report(tmp_path):
    report = Report(question="q", summary="s")
    path = write_report(report, tmp_path / "report.md")
    assert (tmp_path / "report.md").read_text().startswith("# Data Analysis: q")
    assert path.endswith("report.md")
