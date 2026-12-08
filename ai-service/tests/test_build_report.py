"""9.6d: the report builder fills placeholders from the reports and refuses unknown ones."""
from pathlib import Path

from scripts import build_report
from scripts.build_report import OUTPUT, TEMPLATE, build

REPORTS = Path(__file__).resolve().parents[1] / "reports"


def test_placeholders_are_filled_from_the_reports():
    text, problems = build(
        "<!-- header -->\nCAGR {{n:backtest_main/platform/cagr:pct1}}; folds {{j:ml_study.json:n_folds:int}}.\n"
        "{{table:T1_strategies}}\n{{figure:F1_growth:Growth}}\n",
        REPORTS,
    )
    assert problems == []
    assert "<!-- header -->" not in text and "GENERATED" in text
    assert "Table 1." in text
    assert "![Growth](../../ai-service/reports/figures/F1_growth.svg)" in text
    import json
    bt = json.loads((REPORTS / "backtest_main.json").read_text(encoding="utf-8"))
    cagr = next(s for s in bt["strategies"] if s["id"] == "platform")["metrics"]["cagr"]
    assert f"CAGR {cagr * 100:.1f}%;" in text


def test_every_kind_of_bad_placeholder_is_reported():
    _, problems = build(
        "{{n:no/such/key:pct1}} {{n:backtest_main/platform/cagr:weird}} {{j:ml_study.json:nope.x:raw}} "
        "{{j:missing.json:a:raw}} {{j:only-two:parts}} {{table:T99}} {{figure:F99:x}}",
        REPORTS,
    )
    assert len(problems) == 7
    assert any("no headline number" in p for p in problems)
    assert any("unknown format" in p for p in problems)
    assert any("no table" in p for p in problems) and any("no figure" in p for p in problems)


def test_committed_report_is_in_sync_with_template_and_reports():
    text, problems = build(TEMPLATE.read_text(encoding="utf-8"))
    assert problems == []
    assert OUTPUT.read_text(encoding="utf-8") == text, "run `python -m scripts.build_report`"


def test_main_refuses_to_write_on_problems(tmp_path, monkeypatch):
    bad = tmp_path / "t.md"
    bad.write_text("{{n:nope:pct1}}", encoding="utf-8")
    out = tmp_path / "out.md"
    monkeypatch.setattr(build_report, "TEMPLATE", bad)
    monkeypatch.setattr(build_report, "OUTPUT", out)
    assert build_report.main() == 1
    assert not out.exists()
