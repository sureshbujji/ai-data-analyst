import json
from pathlib import Path

from ai_data_analyst.eval import load_golden, run_golden

GOLDEN = Path(__file__).parent.parent / "eval" / "golden.json"


def test_load_golden():
    cases = load_golden(GOLDEN)
    assert len(cases) == 6
    assert cases[0]["name"] == "total-revenue"


def test_golden_eval_all_pass(agent):
    summary = run_golden(agent, GOLDEN)
    assert summary.total == 6
    assert summary.passed == 6, [
        (r.name, r.failures) for r in summary.results if not r.passed
    ]


def test_golden_eval_detects_wrong_expectation(agent, tmp_path):
    data = json.loads(GOLDEN.read_text())
    data["cases"][0]["checks"][0]["expected"] = 1.0
    tampered = tmp_path / "golden.json"
    tampered.write_text(json.dumps(data))
    summary = run_golden(agent, tampered)
    assert summary.passed == 5
    failed = [r for r in summary.results if not r.passed]
    assert failed[0].name == "total-revenue"
    assert failed[0].failures


def test_golden_eval_summary_dict(agent):
    summary = run_golden(agent, GOLDEN)
    data = summary.to_dict()
    assert data["passed"] == 6
    assert data["total"] == 6
    assert len(data["cases"]) == 6
