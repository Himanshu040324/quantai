"""9.3a: baseline strategies and new metrics, each checked against a hand-computed toy case."""
import math

import numpy as np
import pandas as pd
import pytest

from modules.backtest.internal.metrics import (
    expected_shortfall,
    time_under_water,
    worst_full_year,
)
from modules.backtest.internal.service import sixty_forty_weights
from modules.optimization import point_in_time_weights
from modules.optimization.internal.risk_parity import (
    RiskParityError,
    risk_contributions,
    risk_parity_weights,
)
from tests.test_backtest import synthetic_prices
from tests.test_optimization import TICKERS


# ------------------------------------------------------------------ risk parity
def test_risk_parity_with_uncorrelated_assets_is_inverse_volatility():
    vols = np.array([0.1, 0.2, 0.4])
    w = risk_parity_weights(np.diag(vols**2))
    expected = (1 / vols) / (1 / vols).sum()          # 4/7, 2/7, 1/7
    assert w == pytest.approx(expected, abs=1e-9)
    assert w == pytest.approx([4 / 7, 2 / 7, 1 / 7], abs=1e-9)


def test_risk_parity_equalises_risk_contributions_with_correlation():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(6, 6))
    cov = a @ a.T + 0.5 * np.eye(6)
    w = risk_parity_weights(cov)
    assert w.sum() == pytest.approx(1.0) and (w > 0).all()
    assert risk_contributions(w, cov) == pytest.approx(np.full(6, 1 / 6), abs=1e-8)


def test_risk_parity_two_identical_assets_split_evenly():
    cov = np.array([[0.04, 0.02], [0.02, 0.04]])
    assert risk_parity_weights(cov) == pytest.approx([0.5, 0.5])


def test_risk_parity_rejects_bad_covariance():
    with pytest.raises(RiskParityError):
        risk_parity_weights(np.diag([0.04, 0.0]))
    with pytest.raises(RiskParityError):
        risk_parity_weights(np.ones((2, 3)))


# ------------------------------------------------------------------ 60/40
def test_sixty_forty_splits_equity_and_bonds_and_ignores_gold():
    w = sixty_forty_weights(["^BSESN", "SPY", "EEM", "TLT", "IEF", "GLD"])
    assert w == pytest.approx({"^BSESN": 0.2, "SPY": 0.2, "EEM": 0.2, "TLT": 0.2, "IEF": 0.2, "GLD": 0.0})
    w = sixty_forty_weights(["RELIANCE.NS", "TCS.NS", "TLT"])
    assert w == pytest.approx({"RELIANCE.NS": 0.3, "TCS.NS": 0.3, "TLT": 0.4})


def test_sixty_forty_needs_both_groups():
    from modules.backtest.internal.engine import BacktestError

    with pytest.raises(BacktestError):
        sixty_forty_weights(["SPY", "GLD"])


# ------------------------------------------------------------------ windowed baselines
@pytest.mark.parametrize("mode", ["min_cvar", "min_variance", "risk_parity"])
def test_new_modes_are_walk_forward_safe(mode):
    prices = synthetic_prices()
    as_of = prices[TICKERS[0]].index[1000]
    base = point_in_time_weights(prices, as_of, 3 * 365, 2.5, mode)
    tampered = {t: s.copy() for t, s in prices.items()}
    for s in tampered.values():
        s[s.index > as_of] *= np.linspace(1, 50, int((s.index > as_of).sum()))
    assert point_in_time_weights(tampered, as_of, 3 * 365, 2.5, mode) == pytest.approx(base, abs=1e-6)
    assert sum(base.values()) == pytest.approx(1.0) and min(base.values()) >= -1e-9


@pytest.mark.parametrize("mode", ["min_cvar", "min_variance"])
def test_capped_modes_respect_the_25pct_cap(mode):
    prices = synthetic_prices()
    w = point_in_time_weights(prices, prices[TICKERS[0]].index[1200], 3 * 365, 2.5, mode)
    assert max(w.values()) <= 0.25 + 1e-6


def test_min_variance_has_lower_in_window_variance_than_equal_weight_and_markowitz():
    prices = synthetic_prices()
    as_of = prices[TICKERS[0]].index[1200]
    window = {t: np.log(s[(s.index <= as_of) & (s.index > as_of - pd.Timedelta(days=3 * 365))]).diff().dropna()
              for t, s in prices.items()}
    cov = pd.DataFrame(window).dropna().cov().to_numpy()
    def var(w):
        v = np.array([w[t] for t in TICKERS])
        return float(v @ cov @ v)
    mv = point_in_time_weights(prices, as_of, 3 * 365, 2.5, "min_variance")
    hist = point_in_time_weights(prices, as_of, 3 * 365, 2.5, "historical")
    assert var(mv) <= var({t: 1 / len(TICKERS) for t in TICKERS}) + 1e-12
    assert var(mv) <= var(hist) + 1e-12


# ------------------------------------------------------------------ metrics
def test_expected_shortfall_is_the_mean_of_the_worst_five_percent():
    r = np.arange(-0.10, 0.10, 0.001)[:200]   # 200 returns: worst 10 are -0.100..-0.091
    assert expected_shortfall(r, 0.95) == pytest.approx(np.mean(r[:10]))
    assert expected_shortfall([0.01, -0.02, 0.03], 0.95) == pytest.approx(-0.02)   # at least one


def test_worst_full_year_skips_partial_years():
    idx = pd.bdate_range("2019-07-01", "2021-12-31")
    r = pd.Series(0.0, index=idx)
    r[idx.year == 2019] = -0.01                  # partial year: a disaster, but must be skipped
    r[r.index == pd.Timestamp("2020-06-01")] = -0.05
    r[r.index == pd.Timestamp("2021-06-01")] = -0.02
    year, ret = worst_full_year(r)
    assert year == 2020 and ret == pytest.approx(-0.05)


def test_time_under_water_counts_the_longest_run_and_share():
    idx = pd.bdate_range("2020-01-01", periods=10)
    r = pd.Series([0.10, -0.05, 0.01, 0.01, 0.10, 0.0, -0.01, 0.02, 0.0, 0.0], index=idx)
    longest, share = time_under_water(r)
    # wealth: 1.1, 1.045, 1.055, 1.066, 1.172 (new peak), 1.172, 1.161, 1.184 (new peak), same, same
    assert longest == 3 and share == pytest.approx(4 / 10)
    assert math.isclose(time_under_water(pd.Series([0.01] * 5, index=idx[:5]))[1], 0.0)
