"""Phase 3 optimizer tests (the suite that was still outstanding): solvers,
frontier, CVaR, covariance helpers and the HTTP endpoints. Prices are
synthetic and injected, so no Mongo data or network is needed."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from modules.optimization.internal import service as opt_service
from modules.optimization.internal.constants import MAX_SINGLE_ASSET_WEIGHT
from modules.optimization.internal.covariance import (
    TRADING_DAYS_PER_YEAR,
    align_returns,
    compute_annualized_stats,
    to_scenario_matrix,
)
from modules.optimization.internal.cvar_solver import _historical_cvar, solve_min_cvar
from modules.optimization.internal.frontier import compute_frontier
from modules.optimization.internal.solver import (
    OptimizationError,
    solve_markowitz,
    solve_max_return,
    solve_min_variance,
    solve_target_return,
)

TICKERS = ["RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS", "NIFTYBEES.NS", "AAPL", "MSFT", "NVDA"]


def synthetic_returns(n_days=500, seed=0):
    """8 assets, one common market factor, and EXACT annual means.

    Noise is de-meaned so the expected returns are the ones set here rather
    than whatever the random sample happened to produce (sample means over 500
    days are so noisy they can pin arbitrary assets at the 25% cap).
    """
    rng = np.random.default_rng(seed)
    market = rng.normal(0, 0.008, n_days)
    annual_means = np.array([0.08, 0.10, 0.06, 0.09, 0.05, 0.14, 0.12, 0.30])
    vols = np.array([0.010, 0.009, 0.011, 0.008, 0.005, 0.012, 0.011, 0.030])
    noise = 0.6 * market[:, None] + rng.normal(size=(n_days, 8)) * vols
    noise = noise - noise.mean(axis=0)
    return pd.DataFrame(annual_means / 252 + noise, columns=TICKERS)


def stats(seed=0):
    aligned = synthetic_returns(seed=seed)
    mean, cov = compute_annualized_stats(aligned)
    return aligned, mean, cov


def assert_valid_weights(weights):
    assert weights.sum() == pytest.approx(1.0, abs=1e-6)
    assert (weights >= -1e-9).all()
    assert (weights <= MAX_SINGLE_ASSET_WEIGHT + 1e-6).all()


# ------------------------------------------------------------- covariance

def test_annualised_stats_are_the_sample_moments_times_252():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"a": rng.normal(0.001, 0.01, 5000), "b": rng.normal(0, 0.02, 5000)})
    mean, cov = compute_annualized_stats(df)
    assert np.allclose(mean, df.mean().to_numpy() * TRADING_DAYS_PER_YEAR)
    assert np.allclose(cov, df.cov().to_numpy() * TRADING_DAYS_PER_YEAR)
    assert np.allclose(cov, cov.T)
    # sanity on scale: daily sd 1% -> annual variance ~ 0.01^2 * 252
    assert cov[0, 0] == pytest.approx(0.01**2 * TRADING_DAYS_PER_YEAR, rel=0.1)


def test_align_returns_drops_empty_series_and_misaligned_dates():
    idx = pd.bdate_range("2025-01-01", periods=10)
    full = pd.Series(np.arange(10) / 100, index=idx)
    shorter = pd.Series(np.arange(6) / 100, index=idx[4:])
    aligned, excluded = align_returns({"A": full, "B": shorter, "C": pd.Series(dtype=float)})
    assert excluded == ["C"] and list(aligned.columns) == ["A", "B"]
    assert len(aligned) == 6 and not aligned.isna().any().any()


def test_align_returns_all_empty_gives_empty_frame():
    aligned, _ = align_returns({"A": pd.Series(dtype=float)})
    assert aligned.empty


def test_scenario_matrix_is_raw_daily_not_annualised():
    aligned, _, _ = stats()
    s = to_scenario_matrix(aligned)
    assert s.shape == aligned.shape and np.allclose(s, aligned.to_numpy())


# ----------------------------------------------------------------- Markowitz

def test_markowitz_respects_all_constraints():
    _, mean, cov = stats()
    assert_valid_weights(solve_markowitz(mean, cov, 2.5).weights)


def test_higher_risk_aversion_means_lower_variance_and_return():
    _, mean, cov = stats()
    aggressive = solve_markowitz(mean, cov, 1.2)
    conservative = solve_markowitz(mean, cov, 4.0)
    assert conservative.expected_variance < aggressive.expected_variance
    assert conservative.expected_return <= aggressive.expected_return + 1e-9


def test_cap_binds_when_one_asset_dominates():
    mean = np.array([0.50, 0.01, 0.01, 0.01, 0.01])
    cov = np.eye(5) * 0.04
    w = solve_markowitz(mean, cov, 0.1).weights
    assert w[0] == pytest.approx(MAX_SINGLE_ASSET_WEIGHT, abs=1e-4)


def test_min_variance_has_variance_no_greater_than_any_markowitz():
    _, mean, cov = stats()
    floor = solve_min_variance(mean, cov).expected_variance
    for lam in (1.2, 2.5, 4.0):
        assert solve_markowitz(mean, cov, lam).expected_variance >= floor - 1e-9


def test_target_return_is_met():
    _, mean, cov = stats()
    lo, hi = solve_min_variance(mean, cov).expected_return, solve_max_return(mean, cov).expected_return
    target = (lo + hi) / 2
    assert solve_target_return(mean, cov, target).expected_return >= target - 1e-6


def test_fewer_than_four_assets_is_infeasible_under_the_cap():
    with pytest.raises(OptimizationError, match="Infeasible"):
        solve_markowitz(np.array([0.1, 0.2, 0.3]), np.eye(3) * 0.04, 2.5)


def test_shape_mismatch_raises():
    with pytest.raises(OptimizationError, match="Shape mismatch"):
        solve_markowitz(np.zeros(5), np.eye(4), 2.5)


# ------------------------------------------------------------------ frontier

def test_frontier_is_ordered_efficient_and_valid():
    _, mean, cov = stats()
    points = compute_frontier(mean, cov, num_points=15)
    returns = [p.expected_return for p in points]
    variances = [p.expected_variance for p in points]
    assert returns == sorted(returns)
    assert all(b >= a - 1e-9 for a, b in zip(variances, variances[1:]))  # more return, more risk
    for p in points:
        assert_valid_weights(p.weights)


def test_recommended_portfolio_lies_on_or_inside_the_frontier():
    _, mean, cov = stats()
    points = compute_frontier(mean, cov, num_points=40)
    rec = solve_markowitz(mean, cov, 2.5)
    on_frontier = solve_target_return(mean, cov, rec.expected_return)
    assert on_frontier.expected_variance == pytest.approx(rec.expected_variance, rel=1e-3)
    assert points[0].expected_return <= rec.expected_return <= points[-1].expected_return + 1e-9


def test_frontier_collapses_to_one_point_when_returns_are_equal():
    cov = np.diag([0.02, 0.03, 0.04, 0.05, 0.06])
    assert len(compute_frontier(np.full(5, 0.08), cov)) == 1


# ---------------------------------------------------------------------- CVaR

def test_cvar_weights_valid_and_no_worse_than_equal_weight():
    aligned, mean, cov = stats()
    scenarios = to_scenario_matrix(aligned)
    result, cvar = solve_min_cvar(scenarios, mean, cov)
    assert_valid_weights(result.weights)
    equal = _historical_cvar(scenarios @ np.full(8, 1 / 8), 0.95)
    assert cvar <= equal + 1e-4
    assert cvar > 0


def test_cvar_differs_from_markowitz_allocation():
    aligned, mean, cov = stats()
    cvar_w = solve_min_cvar(to_scenario_matrix(aligned), mean, cov)[0].weights
    mark_w = solve_markowitz(mean, cov, 2.5).weights
    assert np.abs(cvar_w - mark_w).max() > 0.01


# ------------------------------------------------------------------- API

def fake_ohlcv_factory(empty=False):
    returns = synthetic_returns()
    dates = pd.bdate_range(end="2026-12-04", periods=len(returns) + 1)

    async def fake(db, ticker, years):
        if empty:
            return SimpleNamespace(bars=[], bar_count=0, source="cache")
        prices = 100 * np.exp(np.concatenate([[0.0], returns[ticker].cumsum().to_numpy()]))
        bars = [SimpleNamespace(date=d.date(), adj_close=float(p)) for d, p in zip(dates, prices)]
        return SimpleNamespace(bars=bars, bar_count=len(bars), source="cache")

    return fake


@pytest.fixture
def prices(monkeypatch):
    monkeypatch.setattr(opt_service, "get_ohlcv_cached", fake_ohlcv_factory())


async def test_post_optimize_returns_valid_allocation(client, db, prices):
    res = await client.post("/optimize", json={"risk_lambda": 2.5})
    assert res.status_code == 200
    body = res.json()
    weights = np.array([a["weight"] for a in body["allocations"]])
    assert_valid_weights(weights) and len(weights) == 8
    assert body["expected_variance"] > 0


async def test_risk_appetite_visibly_changes_the_allocation(client, db, prices):
    agg = (await client.post("/optimize", json={"risk_lambda": 1.2})).json()
    con = (await client.post("/optimize", json={"risk_lambda": 4.0})).json()
    assert con["expected_variance"] < agg["expected_variance"]
    wa = [a["weight"] for a in agg["allocations"]]
    wc = [a["weight"] for a in con["allocations"]]
    assert max(abs(x - y) for x, y in zip(wa, wc)) > 0.01


async def test_post_frontier_includes_recommended_point(client, db, prices):
    body = (await client.post("/optimize/frontier", json={"risk_lambda": 2.5, "num_points": 10})).json()
    assert len(body["frontier"]) >= 2 and len(body["tickers"]) == 8
    rets = [p["target_return"] for p in body["frontier"]]
    assert min(rets) - 1e-9 <= body["recommended"]["expected_return"] <= max(rets) + 1e-9


async def test_post_cvar_reports_confidence_and_cvar(client, db, prices):
    body = (await client.post("/optimize/cvar", json={"risk_lambda": 2.5})).json()
    assert body["confidence_level"] == 0.95 and body["cvar"] > 0


async def test_no_price_data_is_503(client, db, monkeypatch):
    monkeypatch.setattr(opt_service, "get_ohlcv_cached", fake_ohlcv_factory(empty=True))
    assert (await client.post("/optimize", json={"risk_lambda": 2.5})).status_code == 503


@pytest.mark.parametrize("payload", [{"risk_lambda": 0}, {"risk_lambda": -1}, {}])
async def test_invalid_request_is_422(client, db, prices, payload):
    assert (await client.post("/optimize", json=payload)).status_code == 422
