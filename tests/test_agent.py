from pathlib import Path

from ai_data_analyst.reporter import render_markdown


def test_analyze_total_revenue(agent, tmp_path):
    report = agent.analyze("What is our total revenue?")
    assert abs(report.key_numbers["total_revenue"] - 157009.42) < 0.01
    assert report.key_numbers["row_count_sales"] == 240
    assert report.verification is not None and report.verification.passed
    assert report.markdown_path is not None
    assert Path(report.markdown_path).exists()
    assert "157,009.42" in render_markdown(report)


def test_analyze_top_region_creates_chart(agent):
    report = agent.analyze("Which region brings in the most revenue?")
    assert abs(report.key_numbers["top_region_revenue"] - 49085.31) < 0.01
    assert len(report.charts) == 1
    assert report.charts[0].kind == "bar"
    assert Path(report.charts[0].path).exists()
    assert "East" in render_markdown(report)


def test_analyze_trend_creates_line_chart(agent):
    report = agent.analyze("How does revenue trend month by month in 2025?")
    assert abs(report.key_numbers["best_month_revenue"] - 18933.54) < 0.01
    assert any(c.kind == "line" for c in report.charts)
    assert "2025-10" in render_markdown(report)


def test_analyze_compare_channels(agent):
    report = agent.analyze("Compare Online vs Retail revenue")
    assert abs(report.key_numbers["revenue_online"] - 73922.01) < 0.01
    assert abs(report.key_numbers["revenue_retail"] - 83087.41) < 0.01


def test_analyze_average_order_value(agent):
    report = agent.analyze("What is the average order value?")
    assert abs(report.key_numbers["avg_revenue"] - 654.21) < 0.01


def test_analyze_top_products(agent):
    report = agent.analyze("What are the top 3 products by revenue?")
    assert abs(report.key_numbers["top_product_revenue"] - 68996.55) < 0.01
    assert "Gadget Y" in render_markdown(report)


def test_analyze_remembers_in_memory(agent):
    agent.analyze("What is our total revenue?")
    assert len(agent.memory.entries) == 1
    assert agent.memory.entries[0].question == "What is our total revenue?"


def test_follow_up_links_prior_analysis(agent):
    agent.analyze("What is our total revenue?")
    report = agent.follow_up("Which region brings in the most revenue?")
    assert any("Follow-up" in c for c in report.caveats)
    assert "prior_total_revenue" in report.key_numbers
    assert abs(report.key_numbers["prior_total_revenue"] - 157009.42) < 0.01


def test_follow_up_without_prior_is_plain_analysis(agent):
    report = agent.follow_up("What is our total revenue?")
    assert not any("Follow-up" in c for c in report.caveats)


def test_analyze_without_charts(agent):
    agent.make_charts = False
    report = agent.analyze("Which region brings in the most revenue?")
    assert report.charts == []
    assert report.markdown_path is not None
