"""Phase 7 tests: walk-forward engine, metrics, bad-tick repair, point-in-time weights and
POST /backtest. All data is synthetic and injected - no network."""
from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from modules.backtest import BacktestError
from modules.backtest.internal import service as bt_service
from modules.backtest.internal.engine import month_end_dates, run_strategy
from modules.backtest.internal.metrics import (
    annual_volatility,
    cagr,
    calendar_year_returns,
    max_drawdown,
    paired_bootstrap_difference,
    sharpe,
    sortino,
    total_return,
)
from modules.market_data import repair_price_spikes
from modules.optimization import point_in_time_weights
from tests.test_optimization import TICKERS


def frame(rets: dict[str, list[float]], start="2020-01-01") -> pd.DataFrame:
    n = len(next(iter(rets.values())))
    index = pd.bdate_range(start, periods=n + 1)
    data = {t: 100.0 * np.concatenate([[1.0], np.cumprod(1.0 + np.array(r))]) for t, r in rets.items()}
    return pd.DataFrame(data, index=index)


# ------------------------------------------------------------------ metrics

def test_metrics_on_a_known_series():
    idx = pd.bdate_range("2020-01-01", periods=4)
    r = pd.Series([0.10, -0.10, 0.10, -0.10], index=idx)
    assert total_return(r) == pytest.approx(1.1 * 0.9 * 1.1 * 0.9 - 1)
    assert max_drawdown(r) == pytest.approx(0.9801 / 1.1 - 1)  # last trough vs the 1.10 peak
    assert max_drawdown(pd.Series([0.1, 0.1], index=idx[:2])) == 0.0


def test_max_drawdown_counts_a_fall_from_the_starting_capital():
    r = pd.Series([-0.2, 0.1], index=pd.bdate_range("2020-01-01", periods=2))
    assert max_drawdown(r) == pytest.approx(-0.2)  # peak is the initial 1.0, not the first close


def test_sharpe_and_sortino_formulas_and_risk_free_shift():
    rng = np.random.default_rng(1)
    r = rng.normal(0.0005, 0.01, 1000)
    assert sharpe(r) == pytest.approx(r.mean() / r.std(ddof=1) * np.sqrt(252))
    assert sharpe(r, 0.05) < sharpe(r)
    downside = np.sqrt(np.mean(np.minimum(r, 0) ** 2))
    assert sortino(r) == pytest.approx(r.mean() / downside * np.sqrt(252))


def test_sortino_is_nan_without_downside_and_sharpe_nan_for_constant_returns():
    assert np.isnan(sortino(np.array([0.01, 0.02, 0.03])))
    assert np.isnan(sharpe(np.array([0.01, 0.01, 0.01])))


def test_cagr_uses_calendar_time():
    idx = pd.DatetimeIndex(["2020-01-01", "2022-01-01"])
    r = pd.Series([0.0, 0.44], index=idx)  # 44% over ~2 years
    assert cagr(r) == pytest.approx(1.44 ** (1 / 2.0) - 1, abs=0.002)


def test_calendar_year_returns_compound_within_each_year():
    idx = pd.DatetimeIndex(["2020-12-30", "2020-12-31", "2021-01-04"])
    r = pd.Series([0.1, 0.1, 0.5], index=idx)
    out = calendar_year_returns(r)
    assert out[2020] == pytest.approx(0.21) and out[2021] == pytest.approx(0.5)


def test_annual_volatility_scales_daily_std():
    r = pd.Series(np.random.default_rng(0).normal(0, 0.01, 500), index=pd.bdate_range("2020-01-01", periods=500))
    assert annual_volatility(r) == pytest.approx(r.std() * np.sqrt(252))


# ---------------------------------------------------------------- bootstrap

def test_bootstrap_of_a_series_against_itself_is_exactly_zero():
    r = np.random.default_rng(0).normal(0.0005, 0.01, 800)
    out = paired_bootstrap_difference(r, r)
    for _diff, lo, hi in out.values():
        assert lo == hi == 0.0


def test_bootstrap_ci_excludes_zero_for_a_clearly_better_series_and_is_reproducible():
    rng = np.random.default_rng(3)
    base = rng.normal(0.0, 0.01, 1500)
    better = base + 0.002  # +0.2% every day, same noise
    out = paired_bootstrap_difference(better, base, seed=7)
    diff, lo, hi = out["annual_return"]
    assert lo > 0 and diff == pytest.approx(0.002 * 252, rel=0.01)
    assert paired_bootstrap_difference(better, base, seed=7) == out


def test_bootstrap_ci_includes_zero_for_two_independent_noise_series():
    rng = np.random.default_rng(5)
    a, b = rng.normal(0.0003, 0.01, 1200), rng.normal(0.0003, 0.01, 1200)
    _d, lo, hi = paired_bootstrap_difference(a, b)["sharpe"]
    assert lo < 0 < hi


def test_bootstrap_rejects_mismatched_or_short_input():
    with pytest.raises(ValueError):
        paired_bootstrap_difference(np.zeros(100), np.zeros(99))
    with pytest.raises(ValueError):
        paired_bootstrap_difference(np.random.rand(10), np.random.rand(10))


# ------------------------------------------------------------------- engine

def test_month_end_dates_are_last_trading_days_and_exclude_the_final_day():
    idx = pd.bdate_range("2020-01-01", "2020-04-15")
    dates = month_end_dates(idx, pd.Timestamp("2020-01-01"))
    assert dates == [pd.Timestamp("2020-01-31"), pd.Timestamp("2020-02-28"), pd.Timestamp("2020-03-31")]
    assert month_end_dates(idx, pd.Timestamp("2020-02-10"))[0] == pd.Timestamp("2020-02-28")


def test_weights_chosen_at_a_date_earn_only_later_returns():
    # Asset A jumps +50% on the first day AFTER the rebalance, then is flat; B is flat.
    rets = {"A": [0.0] * 4 + [0.5] + [0.0] * 5, "B": [0.0] * 10}
    prices = frame(rets)
    rebalance = [prices.index[4]]  # decided at the close of day 4, before the jump on day 5

    full_a = run_strategy("a", prices, lambda d: {"A": 1.0, "B": 0.0}, rebalance, 0.0)
    assert (1 + full_a.daily_returns).prod() == pytest.approx(1.5)
    assert full_a.daily_returns.index[0] == prices.index[5]  # nothing earned on the rebalance day

    # a strategy that "knows" the jump only after it happened (rebalances at day 5) misses it
    late = run_strategy("late", prices, lambda d: {"A": 1.0, "B": 0.0}, [prices.index[5]], 0.0)
    assert (1 + late.daily_returns).prod() == pytest.approx(1.0)


def test_weight_function_only_receives_its_own_rebalance_date():
    prices = frame({"A": [0.01] * 60, "B": [0.0] * 60})
    seen = []
    dates = [prices.index[10], prices.index[30]]
    run_strategy("s", prices, lambda d: seen.append(d) or {"A": 0.5, "B": 0.5}, dates, 0.0)
    assert seen == dates


def test_weights_drift_between_rebalances_and_turnover_reflects_it():
    # A doubles over the first period while B is flat: a 50/50 start drifts to 2/3 - 1/3.
    prices = frame({"A": [0.0, 1.0, 0.0, 0.0, 0.0, 0.0], "B": [0.0] * 6})
    run = run_strategy("s", prices, lambda d: {"A": 0.5, "B": 0.5}, [prices.index[0], prices.index[2]], 0.0)
    assert run.turnovers[0] == pytest.approx(1.0)  # initial purchase from cash
    assert run.turnovers[1] == pytest.approx(2 * abs(0.5 - 2 / 3))  # rebalance back to 50/50
    # buy-and-hold inside the period: 0.5 * 2 + 0.5 * 1 = 1.5 growth over days 1-2
    assert (1 + run.daily_returns.iloc[:2]).prod() == pytest.approx(1.5)


def test_transaction_cost_is_charged_on_turnover_including_the_initial_purchase():
    prices = frame({"A": [0.0] * 5, "B": [0.0] * 5})
    free = run_strategy("s", prices, lambda d: {"A": 1.0, "B": 0.0}, [prices.index[0]], 0.0)
    paid = run_strategy("s", prices, lambda d: {"A": 1.0, "B": 0.0}, [prices.index[0]], 0.001)
    assert (1 + free.daily_returns).prod() == pytest.approx(1.0)
    assert (1 + paid.daily_returns).prod() == pytest.approx(1.0 - 0.001)
    assert paid.cost_drag == pytest.approx(0.001)


def test_engine_rejects_bad_weights_unknown_tickers_and_missing_dates():
    prices = frame({"A": [0.0] * 5, "B": [0.0] * 5})
    d = [prices.index[0]]
    with pytest.raises(BacktestError, match="invalid weights"):
        run_strategy("s", prices, lambda _d: {"A": 0.5, "B": 0.4}, d, 0.0)
    with pytest.raises(BacktestError, match="invalid weights"):
        run_strategy("s", prices, lambda _d: {"A": 1.5, "B": -0.5}, d, 0.0)
    with pytest.raises(BacktestError, match="unknown tickers"):
        run_strategy("s", prices, lambda _d: {"Z": 1.0}, d, 0.0)
    with pytest.raises(BacktestError, match="no rebalance"):
        run_strategy("s", prices, lambda _d: {"A": 1.0}, [], 0.0)
    with pytest.raises(BacktestError, match="cost_rate"):
        run_strategy("s", prices, lambda _d: {"A": 1.0, "B": 0.0}, d, 0.5)


# ------------------------------------------------------------- data quality

def _walk(n=400, seed=0):
    r = np.random.default_rng(seed).normal(0.0004, 0.01, n)
    return pd.Series(100 * np.cumprod(1 + r), index=pd.bdate_range("2018-01-01", periods=n))


def test_a_spike_that_snaps_back_is_removed_and_reported():
    s = _walk()
    bad = s.copy()
    bad.iloc[200] = s.iloc[200] * 0.10  # a -90% bad tick, restored the next day
    fixed, repairs = repair_price_spikes("X", bad)
    assert len(repairs) == 1 and repairs[0].first_date == s.index[200] and repairs[0].n_days == 1
    assert s.index[200] not in fixed.index and len(fixed) == len(s) - 1
    assert fixed.pct_change().abs().max() < 0.10


def test_a_multi_day_glitch_is_removed_whole():
    s = _walk()
    bad = s.copy()
    bad.iloc[250:252] = s.iloc[250:252] * 0.10
    fixed, repairs = repair_price_spikes("X", bad)
    assert repairs[0].n_days == 2 and len(fixed) == len(s) - 2


def test_a_genuine_crash_that_does_not_recover_is_kept():
    s = _walk()
    crash = s.copy()
    crash.iloc[200:] = crash.iloc[200:] * 0.6  # -40% and stays down
    fixed, repairs = repair_price_spikes("X", crash)
    assert repairs == [] and len(fixed) == len(crash)


def test_a_big_move_that_only_partly_reverses_is_kept():
    s = _walk()
    bumpy = s.copy()
    bumpy.iloc[200] = s.iloc[200] * 0.85
    bumpy.iloc[201:] = bumpy.iloc[201:] * 0.93  # drops 15%, claws back to -7%: not restored
    _fixed, repairs = repair_price_spikes("X", bumpy)
    assert repairs == []


def test_short_series_are_returned_unchanged():
    s = _walk(n=40)
    fixed, repairs = repair_price_spikes("X", s)
    assert repairs == [] and fixed.equals(s)


# --------------------------------------------------- point-in-time weights

def synthetic_prices(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2014-01-01", periods=n)
    mus = np.linspace(0.0002, 0.0009, len(TICKERS))
    vols = np.linspace(0.008, 0.02, len(TICKERS))
    out = {}
    for i, t in enumerate(TICKERS):
        out[t] = pd.Series(100 * np.exp(np.cumsum(rng.normal(mus[i], vols[i], n))), index=idx)
    return out


@pytest.mark.parametrize("mode", ["equilibrium", "historical"])
def test_point_in_time_weights_ignore_everything_after_the_as_of_date(mode):
    prices = synthetic_prices()
    as_of = prices[TICKERS[0]].index[1000]
    base = point_in_time_weights(prices, as_of, 3 * 365, 2.5, mode)

    tampered = {t: s.copy() for t, s in prices.items()}
    for s in tampered.values():
        s[s.index > as_of] *= np.linspace(1, 50, int((s.index > as_of).sum()))  # absurd future
    assert point_in_time_weights(tampered, as_of, 3 * 365, 2.5, mode) == pytest.approx(base)


@pytest.mark.parametrize("mode", ["equilibrium", "historical"])
def test_point_in_time_weights_respect_budget_cap_and_no_shorting(mode):
    prices = synthetic_prices()
    w = point_in_time_weights(prices, prices[TICKERS[0]].index[1200], 3 * 365, 2.5, mode)
    assert sum(w.values()) == pytest.approx(1.0)
    assert min(w.values()) >= 0 and max(w.values()) <= 0.25 + 1e-6


def test_point_in_time_weights_refuse_without_enough_history_or_with_a_bad_mode():
    prices = synthetic_prices()
    with pytest.raises(ValueError, match="insufficient history"):
        point_in_time_weights(prices, prices[TICKERS[0]].index[10], 3 * 365, 2.5, "equilibrium")
    with pytest.raises(ValueError, match="unknown mode"):
        point_in_time_weights(prices, prices[TICKERS[0]].index[1000], 3 * 365, 2.5, "magic")


# --------------------------------------------------------------- HTTP route

@pytest.fixture
def bt_env(monkeypatch):
    prices = synthetic_prices(n=2000, seed=11)
    prices["^BSESN"].iloc[900] *= 0.10  # a corrupt tick the service must repair

    async def fake_range(db, ticker, start, end):
        s = prices[ticker]
        bars = [SimpleNamespace(date=d.date(), adj_close=float(v)) for d, v in s.items()]
        return SimpleNamespace(bars=bars, bar_count=len(bars), source="cache")

    monkeypatch.setattr(bt_service, "get_ohlcv_range_inr", fake_range)
    return prices


async def test_backtest_returns_every_strategy_with_consistent_metrics(client, db, bt_env):
    res = await client.post("/backtest", json={"risk_lambda": 2.5})
    assert res.status_code == 200, res.text
    body = res.json()

    ids = ["platform", "historical", "min_cvar", "min_variance", "risk_parity", "sixty_forty", "equal", "benchmark"]
    assert [s["id"] for s in body["strategies"]] == ids
    assert [s["is_recommended"] for s in body["strategies"]] == [i == "platform" for i in ids]
    assert [s["is_benchmark"] for s in body["strategies"]] == [i == "benchmark" for i in ids]
    assert date.fromisoformat(body["start_date"]) < date.fromisoformat(body["end_date"])
    assert body["n_rebalances"] >= 24 and body["tickers"] == TICKERS

    for s in body["strategies"]:
        m = s["metrics"]
        assert m["max_drawdown"] <= 0 and m["annual_volatility"] > 0
        assert s["curve"][0]["value"] == 100.0 and s["curve"][0]["drawdown"] == 0.0
        final = s["curve"][-1]["value"]
        assert final / 100.0 - 1.0 == pytest.approx(m["total_return"], rel=1e-6)
        assert all(p["drawdown"] <= 0 for p in s["curve"])
        assert sum(1 for _ in s["yearly_returns"]) >= 5
        assert m["cvar_95_daily"] < 0 and 0 <= m["share_days_underwater"] <= 1
        assert m["longest_underwater_days"] >= 0
        assert m["worst_year_return"] == pytest.approx(min(
            v for y, v in s["yearly_returns"].items() if int(y) == m["worst_year"]))

    assert [c["versus_id"] for c in body["comparisons"]] == ids[1:]
    assert [c["strategy_id"] for c in body["versus_equal_weight"]] == [i for i in ids if i != "equal"]
    assert all(c["versus_id"] == "equal" for c in body["versus_equal_weight"])
    for c in body["comparisons"]:
        assert c["sharpe_ci_low"] <= c["sharpe_ci_high"] and c["verdict"] in {"better", "worse", "indistinguishable"}


async def test_backtest_reports_the_repaired_tick_and_stays_sane(client, db, bt_env):
    body = (await client.post("/backtest", json={})).json()
    notes = " ".join(body["notes"])
    assert "Data repair: 1 corrupt price tick" in notes and "^BSESN" in notes
    bench = next(s for s in body["strategies"] if s["id"] == "benchmark")
    assert bench["metrics"]["annual_volatility"] < 0.6  # a -90% tick would give > 2.0
    assert any("NO sentiment views" in n for n in body["notes"])
    assert any("survivorship" in n for n in body["notes"])


async def test_backtest_is_deterministic(client, db, bt_env):
    a = (await client.post("/backtest", json={"risk_lambda": 4.0})).json()
    b = (await client.post("/backtest", json={"risk_lambda": 4.0})).json()
    assert a == b


async def test_higher_risk_aversion_gives_a_less_volatile_platform_strategy(client, db, bt_env):
    calm = (await client.post("/backtest", json={"risk_lambda": 6.0})).json()
    bold = (await client.post("/backtest", json={"risk_lambda": 1.2})).json()
    vol = lambda body: next(s for s in body["strategies"] if s["id"] == "platform")["metrics"]["annual_volatility"]
    assert vol(calm) <= vol(bold) + 1e-9


async def test_costs_reduce_every_strategy_that_trades(client, db, bt_env):
    free = (await client.post("/backtest", json={"cost_bps": 0})).json()
    pricey = (await client.post("/backtest", json={"cost_bps": 100})).json()
    for f, p in zip(free["strategies"], pricey["strategies"]):
        assert p["metrics"]["total_return"] < f["metrics"]["total_return"]


@pytest.mark.parametrize("bad", [{"risk_lambda": 0}, {"lookback_years": 9}, {"cost_bps": -1}, {"risk_free_rate": 0.9}])
async def test_backtest_validates_its_inputs(client, bad):
    assert (await client.post("/backtest", json=bad)).status_code == 422


async def test_backtest_refuses_when_history_is_too_short(client, db, monkeypatch):
    short = synthetic_prices(n=900, seed=2)  # 3y window + <24 months

    async def fake_range(db, ticker, start, end):
        bars = [SimpleNamespace(date=d.date(), adj_close=float(v)) for d, v in short[ticker].items()]
        return SimpleNamespace(bars=bars, bar_count=len(bars), source="cache")

    monkeypatch.setattr(bt_service, "get_ohlcv_range_inr", fake_range)
    res = await client.post("/backtest", json={})
    assert res.status_code == 422 and "rebalances" in res.json()["detail"]


async def test_backtest_names_a_ticker_with_no_history(client, db, monkeypatch):
    async def fake_range(db, ticker, start, end):
        return SimpleNamespace(bars=[], bar_count=0, source="cache")

    monkeypatch.setattr(bt_service, "get_ohlcv_range_inr", fake_range)
    res = await client.post("/backtest", json={})
    assert res.status_code == 422 and "no price history" in res.json()["detail"]
