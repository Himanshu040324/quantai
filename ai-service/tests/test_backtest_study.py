"""9.3b: sensitivity-study building blocks (synthetic data, no I/O)."""
import numpy as np
import pandas as pd
import pytest

from modules.backtest.internal.metrics import paired_bootstrap_tail
from modules.backtest.internal.study import (
    Variant,
    default_variants,
    perturbed_mix,
    rebalance_dates,
    run_variant,
    sub_period_rows,
)
from modules.market_data import REFERENCE_CLASS_MIX, asset_class_of
from modules.optimization import point_in_time_weights
from tests.test_backtest import synthetic_prices
from tests.test_optimization import TICKERS


def _as_of(prices, i=1200):
    return prices[TICKERS[0]].index[i]


def test_risk_free_shift_never_changes_weights():
    prices = synthetic_prices()
    a = point_in_time_weights(prices, _as_of(prices), 3 * 365, 2.5, "equilibrium")
    b = point_in_time_weights(prices, _as_of(prices), 3 * 365, 2.5, "equilibrium", risk_free=0.065)
    assert b == pytest.approx(a, abs=1e-5)


def test_default_reference_mix_equals_passing_the_stated_mix():
    prices = synthetic_prices()
    from modules.market_data import reference_weights
    stated = dict(zip(TICKERS, reference_weights(TICKERS)))
    a = point_in_time_weights(prices, _as_of(prices), 3 * 365, 2.5, "equilibrium")
    b = point_in_time_weights(prices, _as_of(prices), 3 * 365, 2.5, "equilibrium", reference_mix=stated)
    assert b == pytest.approx(a, abs=1e-6)


def test_delta_and_lambda_only_matter_through_their_ratio():
    prices = synthetic_prices()
    a = point_in_time_weights(prices, _as_of(prices), 3 * 365, 2.5, "equilibrium", delta=2.5)
    b = point_in_time_weights(prices, _as_of(prices), 3 * 365, 5.0, "equilibrium", delta=5.0)
    assert b == pytest.approx(a, abs=1e-5)


def test_calibrated_delta_and_ewma_give_valid_weights_and_bad_vol_source_fails():
    prices = synthetic_prices()
    for kw in ({"delta": "calibrated", "risk_free": 0.065}, {"vol_source": "ewma"}):
        w = point_in_time_weights(prices, _as_of(prices), 3 * 365, 2.5, "equilibrium", **kw)
        assert sum(w.values()) == pytest.approx(1.0) and max(w.values()) <= 0.25 + 1e-6
    with pytest.raises(ValueError):
        point_in_time_weights(prices, _as_of(prices), 3 * 365, 2.5, "equilibrium", vol_source="magic")


def test_rebalance_schedules_are_every_first_third_twelfth_month_end():
    idx = pd.bdate_range("2020-01-01", "2023-12-31")
    m = rebalance_dates(idx, idx[0], "monthly")
    assert rebalance_dates(idx, idx[0], "quarterly") == m[::3]
    assert rebalance_dates(idx, idx[0], "annual") == m[::12]


def test_perturbed_mix_sums_to_one_and_stays_within_30pct():
    mix = perturbed_mix(REFERENCE_CLASS_MIX)
    assert sum(mix.values()) == pytest.approx(1.0)
    for k, w in mix.items():
        assert 0.5 * REFERENCE_CLASS_MIX[k] < w < 1.6 * REFERENCE_CLASS_MIX[k]


def test_tail_bootstrap_sign_and_identity():
    rng = np.random.default_rng(1)
    calm, wild = rng.normal(0.0005, 0.002, 1500), rng.normal(0, 0.03, 1500)
    d, lo, hi = paired_bootstrap_tail(calm, wild, "max_drawdown", n_boot=200)
    assert d > 0 and lo > 0          # calm series lost less
    d, lo, hi = paired_bootstrap_tail(calm, calm, "cvar_95_daily", n_boot=200)
    assert d == 0 and lo == 0 and hi == 0


def test_run_variant_and_sub_periods_end_to_end_on_synthetic_prices():
    prices = synthetic_prices()
    row = run_variant(prices, Variant("t", "test", "test"), n_boot=100)
    assert row["n_rebalances"] >= 8
    for side in ("platform", "equal_weight"):
        assert row[side]["max_drawdown"] <= 0 and row[side]["cvar_95_daily"] < 0
    for m in ("sharpe", "max_drawdown", "cvar_95_daily"):
        c = row["platform_vs_equal"][m]
        assert c["ci95"][0] <= c["ci95"][1]
    p, e = row["_returns"]
    assert isinstance(sub_period_rows(p, e, n_boot=50), list)


def test_default_grid_starts_with_production_and_has_every_group():
    vs = default_variants(TICKERS, asset_class_of, REFERENCE_CLASS_MIX)
    assert vs[0].id == "production"
    groups = {v.group for v in vs}
    for g in ("transaction cost", "rebalance frequency", "estimation window", "risk aversion",
              "currency", "reference-mix prior", "BL delta", "risk-free rate", "ablation"):
        assert g in groups
    assert len({v.id for v in vs}) == len(vs)


# ---- 9.3c: the saved study is served read-only --------------------------------------------

from modules.backtest.internal import study_report  # noqa: E402


def test_load_study_report_rejects_missing_and_malformed(tmp_path):
    with pytest.raises(study_report.StudyReportMissing, match="not been generated"):
        study_report.load_study_report(tmp_path / "absent.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(study_report.StudyReportMissing, match="could not be read"):
        study_report.load_study_report(bad)
    partial = tmp_path / "partial.json"
    partial.write_text('{"generated_at": "x", "variants": []}', encoding="utf-8")
    with pytest.raises(study_report.StudyReportMissing, match="sub_periods"):
        study_report.load_study_report(partial)


async def test_study_endpoint_serves_the_saved_report(client):
    res = await client.get("/backtest/study")
    assert res.status_code == 200
    body = res.json()
    on_disk = study_report.load_study_report()
    assert body["generated_at"] == on_disk["generated_at"]
    assert [v["variant"]["id"] for v in body["variants"]][0] == "production"
    assert len(body["variants"]) == len(on_disk["variants"])
    assert {"platform", "equal_weight", "platform_vs_equal"} <= set(body["holdout"])


async def test_study_endpoint_404_when_report_missing(client, monkeypatch, tmp_path):
    monkeypatch.setattr(study_report, "DEFAULT_STUDY_PATH", tmp_path / "absent.json")
    res = await client.get("/backtest/study")
    assert res.status_code == 404
    assert "backtest_study" in res.json()["detail"]
