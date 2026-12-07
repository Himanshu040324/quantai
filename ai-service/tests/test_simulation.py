"""Phase 5 tests: Monte Carlo engine, stress replay, market_data range cache and POST /simulate.
Everything is synthetic and injected - no network, no real price history."""
from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from modules.market_data import get_ohlcv_range
from modules.market_data.internal import service as md_service
from modules.market_data.internal.schemas import OHLCVBar
from modules.market_data.internal.yfinance_client import TickerFetchError
from modules.optimization.internal import service as opt_service
from modules.simulation import SimulationRequest
from modules.simulation.internal import service as sim_service
from modules.simulation.internal.constants import STRESS_SCENARIOS
from modules.simulation.internal.money import array_to_minor_units, to_minor_units
from modules.simulation.internal.monte_carlo import (
    SimulationError,
    covariance_factor,
    probability_at_least,
    probability_below,
    simulate_wealth,
)
from modules.simulation.internal.stress import ScenarioDataError, replay_scenario
from tests.test_optimization import TICKERS, fake_ohlcv_factory

TINY = 1e-14  # "zero" volatility that still keeps the covariance factorisable


def run(weights, mu, cov, initial=1_000_000, monthly=0, months=12, n=2_000, seed=1):
    return simulate_wealth(
        np.array(weights, float), np.array(mu, float), np.array(cov, float),
        initial, monthly, months, n, seed,
    )


# ------------------------------------------------------------------ engine

def test_zero_risk_zero_return_only_accumulates_contributions():
    r = run([1.0], [0.0], [[TINY]], initial=0, monthly=1_000, months=24)
    assert (r.terminal == 24_000).all()
    assert r.total_contributed == 24_000
    assert [int(b) for b in r.bands[:4, 2]] == [0, 1_000, 2_000, 3_000]


def test_zero_risk_growth_compounds_at_the_expected_return():
    r = run([1.0], [0.06], [[TINY]], initial=1_000_000, months=120)
    assert r.terminal[0] == pytest.approx(1_000_000 * np.exp(0.06 * 10), rel=1e-6)
    assert (r.terminal.max() - r.terminal.min()) / r.terminal.mean() < 1e-5   # vol ~1e-7: dispersion is negligible


def test_single_asset_matches_lognormal_theory():
    m, sigma, years = 0.08, 0.20, 10
    r = run([1.0], [m], [[sigma**2]], initial=1_000_000, months=years * 12, n=20_000, seed=7)
    median_theory = 1_000_000 * np.exp((m - 0.5 * sigma**2) * years)
    mean_theory = 1_000_000 * np.exp(m * years)
    assert np.median(r.terminal) == pytest.approx(median_theory, rel=0.04)
    assert r.terminal.mean() == pytest.approx(mean_theory, rel=0.04)


def test_cross_asset_correlation_is_respected():
    sigma = 0.20
    for rho in (0.9, -0.9, 0.0):
        cov = [[sigma**2, rho * sigma**2], [rho * sigma**2, sigma**2]]
        r = run([0.5, 0.5], [0.0, 0.0], cov, initial=10**9, months=1, n=50_000, seed=3)
        simulated = (r.terminal / 10**9 - 1).std()
        theory = np.sqrt(0.25 * sigma**2 * (2 + 2 * rho) / 12)
        assert simulated == pytest.approx(theory, rel=0.05), rho


def test_same_seed_same_output_and_different_seed_differs():
    args = dict(weights=[0.6, 0.4], mu=[0.07, 0.05], cov=[[0.04, 0.01], [0.01, 0.02]], months=36)
    a, b, c = run(**args, seed=5), run(**args, seed=5), run(**args, seed=6)
    assert np.array_equal(a.terminal, b.terminal) and np.array_equal(a.bands, b.bands)
    assert not np.array_equal(a.terminal, c.terminal)


def test_bands_are_ordered_and_start_at_the_initial_amount():
    r = run([1.0], [0.07], [[0.04]], initial=500_000, monthly=10_000, months=60, n=3_000)
    assert r.bands.shape == (61, 5)
    assert (r.bands[0] == 500_000).all()
    assert (np.diff(r.bands, axis=1) >= 0).all()
    assert r.total_contributed == 500_000 + 10_000 * 60


def test_probability_helpers_use_inclusive_target_and_strict_loss():
    terminal = np.array([90, 100, 110, 120])
    assert probability_at_least(terminal, 110) == 0.5
    assert probability_below(terminal, 100) == 0.25


def test_zero_risk_run_has_zero_probability_of_loss():
    r = run([1.0], [0.0], [[TINY]], initial=1_000_000, monthly=500, months=12)
    assert probability_below(r.terminal, r.total_contributed) == 0.0
    assert probability_at_least(r.terminal, r.total_contributed) == 1.0


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(weights=[0.5, 0.4]),                       # does not sum to 1
        dict(weights=[1.2, -0.2]),                      # negative weight
        dict(initial=0, monthly=0),                     # nothing invested
        dict(cov=[[0.04, 0.02], [0.0, 0.04]]),          # not symmetric
        dict(mu=[0.05]),                                # shape mismatch
        dict(months=0),
    ],
)
def test_invalid_inputs_are_rejected(kwargs):
    base = dict(weights=[0.5, 0.5], mu=[0.05, 0.05], cov=[[0.04, 0.0], [0.0, 0.04]], months=12)
    with pytest.raises(SimulationError):
        run(**{**base, **kwargs})


def test_covariance_factor_survives_a_singular_matrix():
    cov = np.array([[0.04, 0.04], [0.04, 0.04]])  # two perfectly correlated assets
    factor = covariance_factor(cov)
    assert np.allclose(factor @ factor.T, cov, atol=1e-9)


def test_long_horizon_runs_without_storing_every_path():
    r = run([1.0], [0.06], [[0.04]], months=600, n=1_000)
    assert r.bands.shape == (601, 5)


def test_money_helpers_round_half_even_to_integers():
    assert to_minor_units(2.5) == 2 and to_minor_units(3.5) == 4 and isinstance(to_minor_units(1.2), int)
    assert array_to_minor_units(np.array([0.4, 1.6])) == [0, 2]


# ------------------------------------------------------------------ stress

def series(values, start="2020-02-19"):
    return pd.Series(values, index=pd.bdate_range(start, periods=len(values)))


WINDOW = (date(2020, 2, 19), date(2020, 3, 23))


def window_series(values):
    idx = pd.date_range(WINDOW[0], WINDOW[1], periods=len(values)).normalize()
    return pd.Series(values, index=idx)


def test_replay_matches_hand_calculation():
    prices = {"A": window_series([100, 80, 50]), "B": window_series([100, 100, 100])}
    out = replay_scenario(prices, {"A": 0.5, "B": 0.5}, *WINDOW)
    assert out.portfolio_return == pytest.approx(-0.25)
    assert out.asset_returns == {"A": pytest.approx(-0.5), "B": pytest.approx(0.0)}
    assert sum(out.contributions.values()) == pytest.approx(out.portfolio_return)
    assert out.max_drawdown == pytest.approx(-0.25)


def test_max_drawdown_is_peak_to_trough_not_start_to_end():
    out = replay_scenario({"A": window_series([100, 120, 60, 90])}, {"A": 1.0}, *WINDOW)
    assert out.portfolio_return == pytest.approx(-0.10)
    assert out.max_drawdown == pytest.approx(-0.5)


def test_replay_ignores_zero_weight_assets_and_aligns_calendars():
    a = pd.Series([100, 90, 80], index=pd.to_datetime(["2020-02-19", "2020-03-02", "2020-03-23"]))
    b = pd.Series([50, 55], index=pd.to_datetime(["2020-02-20", "2020-03-23"]))  # starts a day later
    out = replay_scenario({"A": a, "B": b, "Z": pd.Series(dtype=float)}, {"A": 0.5, "B": 0.5, "Z": 0.0}, *WINDOW)
    assert set(out.asset_returns) == {"A", "B"}
    assert out.start_date == date(2020, 2, 20)


@pytest.mark.parametrize("bad", ["missing", "empty", "starts_late", "ends_early"])
def test_replay_refuses_to_approximate_missing_history(bad):
    good = window_series([100, 90, 80])
    prices = {"A": good, "B": good}
    if bad == "empty":
        prices["B"] = pd.Series(dtype=float)
    elif bad == "starts_late":
        prices["B"] = pd.Series([100, 90], index=pd.to_datetime(["2020-03-10", "2020-03-23"]))
    elif bad == "ends_early":
        prices["B"] = pd.Series([100, 90], index=pd.to_datetime(["2020-02-19", "2020-03-02"]))
    else:
        del prices["B"]
    with pytest.raises(ScenarioDataError):
        replay_scenario(prices, {"A": 0.5, "B": 0.5}, *WINDOW)


# ------------------------------------------------------- market_data range

def bars(start, end):
    days = pd.bdate_range(start, end)
    return [
        OHLCVBar(date=d.date(), open=1, high=1, low=1, close=1, adj_close=100 + i, volume=1)
        for i, d in enumerate(days)
    ]


async def test_range_fetches_once_then_serves_from_its_own_cache(db, monkeypatch):
    calls = []

    async def fake_fetch(ticker, start, end):
        calls.append((ticker, start, end))
        return bars(start, end)

    monkeypatch.setattr(md_service, "fetch_ohlcv_range", fake_fetch)
    first = await get_ohlcv_range(db, "AAA", date(2008, 1, 1), date(2008, 6, 30))
    second = await get_ohlcv_range(db, "AAA", date(2008, 1, 1), date(2008, 6, 30))

    assert first.source == "live" and second.source == "cache"
    assert len(calls) == 1 and calls[0][1] < date(2008, 1, 1) < date(2008, 6, 30) < calls[0][2]
    assert first.bars[0].date >= date(2008, 1, 1) and first.bars[-1].date <= date(2008, 6, 30)
    assert second.bar_count == first.bar_count
    assert await db["price_cache"].count_documents({}) == 0   # the rolling cache is untouched


async def test_range_refetches_when_cache_does_not_reach_the_window_edges(db, monkeypatch):
    async def fake_fetch(ticker, start, end):
        return bars(start, end)

    monkeypatch.setattr(md_service, "fetch_ohlcv_range", fake_fetch)
    await get_ohlcv_range(db, "AAA", date(2008, 1, 1), date(2008, 2, 29))
    wider = await get_ohlcv_range(db, "AAA", date(2008, 1, 1), date(2008, 6, 30))
    assert wider.source == "live" and wider.bars[-1].date > date(2008, 5, 1)


async def test_range_rejects_an_inverted_window_and_propagates_source_errors(db, monkeypatch):
    with pytest.raises(ValueError):
        await get_ohlcv_range(db, "AAA", date(2009, 1, 1), date(2008, 1, 1))

    async def failing(*a, **k):
        raise TickerFetchError("no data")

    monkeypatch.setattr(md_service, "fetch_ohlcv_range", failing)
    with pytest.raises(TickerFetchError):
        await get_ohlcv_range(db, "AAA", date(2008, 1, 1), date(2008, 2, 1))


# ---------------------------------------------------------------- endpoint

def fake_range_factory(drop=-0.4, missing=()):
    """Every asset falls linearly by `drop` across any requested window."""
    async def fake(db, ticker, start, end):
        if ticker in missing:
            raise TickerFetchError(f"no data for {ticker}")
        days = pd.bdate_range(start, end)
        prices = 100 * (1 + drop * np.linspace(0, 1, len(days)))
        out = [SimpleNamespace(date=d.date(), adj_close=float(p)) for d, p in zip(days, prices)]
        return SimpleNamespace(bars=out, bar_count=len(out), source="cache")

    return fake


@pytest.fixture
def sim_env(monkeypatch):
    monkeypatch.setattr(opt_service, "get_ohlcv_cached_inr", fake_ohlcv_factory())

    def no_models():
        raise RuntimeError("models not exported")

    monkeypatch.setattr(opt_service, "get_forecast_models", no_models)
    monkeypatch.setattr(sim_service, "get_ohlcv_range_inr", fake_range_factory())


def payload(**overrides):
    body = {
        "allocations": [{"ticker": "TCS.NS", "weight": 0.5}, {"ticker": "SPY", "weight": 0.5}],
        "initial_amount": 100_000_000,       # 1,000,000.00 in minor units
        "monthly_contribution": 2_000_000,
        "target_amount": 400_000_000,
        "horizon_years": 5,
        "n_paths": 2_000,
    }
    return {**body, **overrides}


async def test_simulate_returns_probability_statements_and_stress_results(client, db, sim_env):
    res = await client.post("/simulate", json=payload())
    assert res.status_code == 200, res.text
    body = res.json()

    assert body["horizon_months"] == 60 and body["n_paths"] == 2_000
    assert body["total_contributed"] == 100_000_000 + 2_000_000 * 60
    assert 0.0 <= body["probability_of_target"] <= 1.0 and 0.0 <= body["probability_of_loss"] <= 1.0
    assert len(body["bands"]) == 61 and body["bands"][0]["p50"] == 100_000_000
    t = body["terminal"]
    assert t["p5"] <= t["p25"] <= t["p50"] <= t["p75"] <= t["p95"]
    assert all(isinstance(t[k], int) for k in t)
    assert [s["id"] for s in body["stress_tests"]] == [s.id for s in STRESS_SCENARIOS]
    assert {s["id"] for s in body["stress_tests"]} >= {"gfc_2008", "covid_2020"}

    covid = next(s for s in body["stress_tests"] if s["id"] == "covid_2020")
    assert covid["status"] == "ok" and covid["portfolio_return"] == pytest.approx(-0.4, abs=0.02)
    assert covid["value_after"] == pytest.approx(60_000_000, rel=0.03)
    assert covid["change"] == covid["value_after"] - covid["value_before"] < 0
    assert covid["max_drawdown"] <= covid["portfolio_return"] + 1e-9
    assert {a["ticker"] for a in covid["assets"]} == {"TCS.NS", "SPY"}
    assert any("Black-Litterman" in n for n in body["notes"])


async def test_same_seed_same_response_and_new_seed_changes_it(client, db, sim_env):
    a = (await client.post("/simulate", json=payload(seed=11))).json()
    b = (await client.post("/simulate", json=payload(seed=11))).json()
    c = (await client.post("/simulate", json=payload(seed=12))).json()
    assert a == b
    assert a["terminal"] != c["terminal"]


async def test_more_monthly_contribution_raises_the_outcome(client, db, sim_env):
    low = (await client.post("/simulate", json=payload(monthly_contribution=0))).json()
    high = (await client.post("/simulate", json=payload(monthly_contribution=5_000_000))).json()
    assert high["terminal"]["p50"] > low["terminal"]["p50"]
    assert high["probability_of_target"] > low["probability_of_target"]


async def test_probability_of_target_is_null_without_a_target(client, db, sim_env):
    body = (await client.post("/simulate", json=payload(target_amount=None))).json()
    assert body["probability_of_target"] is None


async def test_unavailable_history_marks_only_that_scenario(client, db, sim_env, monkeypatch):
    monkeypatch.setattr(sim_service, "get_ohlcv_range_inr", fake_range_factory(missing=("SPY",)))
    res = await client.post("/simulate", json=payload())
    assert res.status_code == 200
    scenarios = res.json()["stress_tests"]
    assert all(s["status"] == "unavailable" and "SPY" in s["reason"] for s in scenarios)
    assert res.json()["probability_of_loss"] is not None   # the Monte Carlo part is unaffected


async def test_zero_weight_assets_need_no_stress_history(client, db, sim_env, monkeypatch):
    monkeypatch.setattr(sim_service, "get_ohlcv_range_inr", fake_range_factory(missing=("GLD",)))
    body = {"allocations": [{"ticker": "TCS.NS", "weight": 1.0}, {"ticker": "GLD", "weight": 0.0}]}
    res = await client.post("/simulate", json=payload(**body))
    assert all(s["status"] == "ok" for s in res.json()["stress_tests"])


@pytest.mark.parametrize(
    "overrides",
    [
        {"allocations": [{"ticker": "TCS.NS", "weight": 0.5}, {"ticker": "SPY", "weight": 0.2}]},
        {"allocations": [{"ticker": "TCS.NS", "weight": 0.5}, {"ticker": "TCS.NS", "weight": 0.5}]},
        {"allocations": []},
        {"initial_amount": 0, "monthly_contribution": 0},
        {"initial_amount": -5},
        {"horizon_years": 0},
        {"horizon_years": 51},
        {"n_paths": 10},
        {"n_paths": 10_000_000},
        {"target_amount": 0},
        {"initial_amount": 1.5},
    ],
)
async def test_invalid_requests_are_422(client, db, sim_env, overrides):
    assert (await client.post("/simulate", json=payload(**overrides))).status_code == 422


async def test_unknown_ticker_is_422_with_a_clear_message(client, db, sim_env):
    res = await client.post(
        "/simulate", json=payload(allocations=[{"ticker": "FAKE", "weight": 1.0}])
    )
    assert res.status_code == 422 and "FAKE" in res.json()["detail"]


async def test_no_price_data_is_503(client, db, monkeypatch):
    monkeypatch.setattr(opt_service, "get_ohlcv_cached_inr", fake_ohlcv_factory(empty=True))
    assert (await client.post("/simulate", json=payload())).status_code == 503


async def test_simulation_request_model_accepts_optimizer_rounded_weights():
    weights = [0.250001, 0.249999, 0.25, 0.25]
    req = SimulationRequest(
        allocations=[{"ticker": t, "weight": w} for t, w in zip(TICKERS, weights)],
        initial_amount=1_000, horizon_years=1,
    )
    assert len(req.allocations) == 4


# ------------------------------------------------------------ stress proxies

def fake_range_with_late_etf(late_ticker="^BSESN"):
    """Like fake_range_factory, but `late_ticker` only has data after 2009 (as on Yahoo)."""
    base = fake_range_factory()

    async def fake(db, ticker, start, end):
        if ticker == late_ticker and end < date(2010, 1, 1):
            return SimpleNamespace(bars=[], bar_count=0, source="cache")
        if ticker == "^NSEI":
            return await fake_range_factory(drop=-0.5)(db, ticker, start, end)
        return await base(db, ticker, start, end)

    return fake


async def test_missing_etf_history_uses_the_index_proxy_and_says_so(client, db, sim_env, monkeypatch):
    monkeypatch.setattr(sim_service, "get_ohlcv_range_inr", fake_range_with_late_etf())
    monkeypatch.setattr(sim_service, "STRESS_PROXIES", {"^BSESN": "^NSEI"})  # the real map is empty
    body = payload(allocations=[{"ticker": "^BSESN", "weight": 0.5}, {"ticker": "SPY", "weight": 0.5}])
    res = await client.post("/simulate", json=body)
    gfc = next(s for s in res.json()["stress_tests"] if s["id"] == "gfc_2008")
    assert gfc["status"] == "ok"
    etf = next(a for a in gfc["assets"] if a["ticker"] == "^BSESN")
    assert etf["proxy_used"] == "^NSEI" and etf["asset_return"] == pytest.approx(-0.5, abs=0.02)
    assert next(a for a in gfc["assets"] if a["ticker"] == "SPY")["proxy_used"] is None
    assert gfc["portfolio_return"] == pytest.approx(-0.45, abs=0.02)


async def test_asset_without_history_or_proxy_makes_the_scenario_unavailable(client, db, sim_env, monkeypatch):
    monkeypatch.setattr(sim_service, "get_ohlcv_range_inr", fake_range_with_late_etf("SPY"))
    res = await client.post("/simulate", json=payload())
    gfc = next(s for s in res.json()["stress_tests"] if s["id"] == "gfc_2008")
    assert gfc["status"] == "unavailable" and "SPY" in gfc["reason"]
