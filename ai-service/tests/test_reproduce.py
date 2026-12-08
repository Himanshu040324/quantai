"""9.4b: headline extraction, run-to-run comparison, generated outputs, end-to-end determinism."""
from datetime import date
from pathlib import Path
from xml.etree import ElementTree

import pandas as pd
import pytest

from scripts import backtest_main, report_outputs, study_data
from scripts.headlines import ABS_TOLERANCE, compare_headlines, headline_numbers
from scripts.study_data import write_snapshot
from tests.test_backtest import synthetic_prices

REPORTS = Path(__file__).resolve().parents[1] / "reports"


def test_compare_headlines_tolerance_and_exact_fields():
    base = {"a/sharpe": 1.304, "a/verdict": "better", "a/folds_won": 39, "a/flag": True}
    assert compare_headlines(base, dict(base)) == []
    assert compare_headlines(base, {**base, "a/sharpe": 1.304 + ABS_TOLERANCE / 2}) == []
    assert compare_headlines(base, {**base, "a/sharpe": 1.304 + ABS_TOLERANCE * 10}) == [
        f"a/sharpe: 1.304 -> {1.304 + ABS_TOLERANCE * 10!r}"
    ]
    assert compare_headlines(base, {**base, "a/verdict": "indistinguishable"}) == [
        "a/verdict: 'better' -> 'indistinguishable'"
    ]
    assert compare_headlines(base, {**base, "a/folds_won": 38}) == ["a/folds_won: 39 -> 38"]
    assert compare_headlines(base, {**base, "a/new": 1.0}) == ["a/new: only in new run"]


def test_headline_numbers_cover_every_committed_report():
    h = headline_numbers(REPORTS)
    prefixes = {k.split("/")[0] for k in h}
    assert prefixes == {"backtest_main", "backtest_study", "ml_study", "walk_forward_volatility"}
    assert isinstance(h["backtest_main/platform/sharpe"], float)
    assert h["backtest_main/comparisons/platform-vs-equal/verdict"] in {"better", "worse", "indistinguishable"}
    assert "backtest_study/production/max_drawdown/verdict" in h
    assert isinstance(h["ml_study/returns/xgboost/has_skill"], bool)


def test_report_outputs_are_deterministic_and_well_formed(tmp_path):
    bt, st, ml = report_outputs.load_reports(REPORTS)
    runs = []
    for name in ("one", "two"):
        out = tmp_path / name
        report_outputs.strategy_tables(bt, out / "tables")
        report_outputs.study_tables(st, out / "tables")
        report_outputs.ml_tables(ml, out / "tables")
        report_outputs.guard_table(out / "tables")
        report_outputs.figures(bt, st, ml, out / "figures")
        runs.append({p.relative_to(out).as_posix(): p.read_bytes() for p in sorted(out.rglob("*.*"))})
    assert runs[0] == runs[1]
    assert len([k for k in runs[0] if k.endswith(".md")]) == 8
    assert len([k for k in runs[0] if k.endswith(".svg")]) == 6

    platform = next(s for s in bt["strategies"] if s["id"] == "platform")
    t1 = runs[0]["tables/T1_strategies.md"].decode()
    assert f"| {platform['name']} | {platform['metrics']['cagr'] * 100:.1f}% |" in t1
    for name, svg in runs[0].items():
        if name.endswith(".svg"):
            root = ElementTree.fromstring(svg)
            assert root.find("{http://www.w3.org/2000/svg}title").text


def _bars(prices: dict[str, pd.Series]) -> dict[str, pd.DataFrame]:
    return {
        t: pd.DataFrame({"open": s, "high": s * 1.01, "low": s * 0.99, "close": s, "adj_close": s,
                         "volume": 1_000_000}, index=s.index)
        for t, s in prices.items()
    }


async def test_same_snapshot_gives_identical_backtest_headlines(tmp_path, monkeypatch):
    prices = synthetic_prices(n=2000, seed=11)
    snap = tmp_path / "snap"
    write_snapshot(snap, {"INR": _bars(prices)}, start=date(2014, 1, 1), source_note="synthetic")
    monkeypatch.setattr(study_data, "TICKER_UNIVERSE", list(prices))
    monkeypatch.chdir(tmp_path)

    reports = []
    for _ in range(2):
        reports.append(await backtest_main.main(snap))
    first = headline_numbers(tmp_path / "reports", ("backtest_main.json",))
    assert first and compare_headlines(first, first) == []
    a, b = reports
    assert {k: v for k, v in a.items() if k != "run_manifest"} == {k: v for k, v in b.items() if k != "run_manifest"}
    for r in reports:
        assert r["run_manifest"]["data"]["source"] == "snapshot"
    assert reports[0]["run_manifest"]["data"]["sha256"] == reports[1]["run_manifest"]["data"]["sha256"]
    assert len(reports[0]["strategies"]) == 8
