import pytest

from ai_data_analyst.cli import main
from tests.conftest import EXAMPLES, SALES_CSV

GOLDEN = EXAMPLES.parent / "eval" / "golden.json"


def test_cli_ask(tmp_path, capsys):
    out = tmp_path / "out"
    code = main([
        "--output", str(out), "ask",
        "--data", str(SALES_CSV),
        "--question", "What is our total revenue?",
    ])
    assert code == 0
    captured = capsys.readouterr()
    assert "Report:" in captured.out
    assert "total_revenue: 157009.42" in captured.out
    assert list(out.glob("report-*.md"))


def test_cli_profile(tmp_path, capsys):
    code = main(["profile", "--data", str(SALES_CSV)])
    assert code == 0
    assert "sales: 240 rows" in capsys.readouterr().out


def test_cli_plan(tmp_path, capsys):
    code = main([
        "plan", "--data", str(SALES_CSV),
        "--question", "Which region brings in the most revenue?",
    ])
    assert code == 0
    assert "aggregate" in capsys.readouterr().out


def test_cli_eval(tmp_path, capsys):
    code = main([
        "--output", str(tmp_path / "out"), "eval",
        "--data", str(SALES_CSV), "--golden", str(GOLDEN),
    ])
    assert code == 0
    assert "Golden eval: 6/6 passed" in capsys.readouterr().out


def test_cli_history(tmp_path, capsys):
    out = tmp_path / "out"
    main([
        "--output", str(out), "ask",
        "--data", str(SALES_CSV),
        "--question", "What is our total revenue?",
    ])
    code = main(["--output", str(out), "history", "-n", "5"])
    assert code == 0
    assert "What is our total revenue?" in capsys.readouterr().out


def test_cli_ask_missing_file(tmp_path, capsys):
    code = main([
        "--output", str(tmp_path / "out"), "ask",
        "--data", "/tmp/does-not-exist-xyz.csv",
        "--question", "What is our total revenue?",
    ])
    assert code == 1
    assert "error:" in capsys.readouterr().err


def test_cli_ask_unsupported_file(tmp_path, capsys):
    code = main([
        "--output", str(tmp_path / "out"), "ask",
        "--data", str(EXAMPLES / "sales.csv").replace(".csv", ".txt"),
        "--question", "What is our total revenue?",
    ])
    assert code == 1


def test_cli_no_command_exits_2():
    with pytest.raises(SystemExit) as exc:
        main([])
    assert exc.value.code == 2
