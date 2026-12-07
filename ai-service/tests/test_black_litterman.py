"""Step 4.8 tests: Black-Litterman maths and POST /optimize/black-litterman."""
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from modules.optimization.internal import service as opt_service
from modules.optimization.internal.black_litterman import (
    BlackLittermanError,
    View,
    combine_views,
    equilibrium_returns,
    forecast_view,
    posterior_returns,
    sentiment_confidence,
    sentiment_view,
)
from modules.optimization.internal.constants import (
    BL_MARKET_DELTA,
    MAX_SINGLE_ASSET_WEIGHT,
    SENTIMENT_MAX_CONFIDENCE,
)
from modules.sentiment.internal import cache_repository as sent_repo
from modules.sentiment.internal.schemas import TickerSentiment
from tests.test_optimization import TICKERS, fake_ohlcv_factory

COV = np.array([[0.04, 0.012, 0.0], [0.012, 0.09, 0.0], [0.0, 0.0, 0.0225]])


def view(index, q, omega=0.005):
    return View(index=index, q=q, omega=omega, source="sentiment", confidence=0.4)


# ------------------------------------------------------------------ maths

def test_equilibrium_is_delta_sigma_w():
    pi = equilibrium_returns(COV)
    assert np.allclose(pi, BL_MARKET_DELTA * COV @ np.full(3, 1 / 3))
    custom = equilibrium_returns(COV, np.array([0.5, 0.3, 0.2]), delta=3.0)
    assert np.allclose(custom, 3.0 * COV @ np.array([0.5, 0.3, 0.2]))


def test_equilibrium_rejects_bad_weights_or_shape():
    with pytest.raises(BlackLittermanError):
        equilibrium_returns(COV, np.array([0.5, 0.6, 0.2]))
    with pytest.raises(BlackLittermanError):
        equilibrium_returns(np.ones((2, 3)))


def test_no_views_returns_the_prior_exactly():
    pi = equilibrium_returns(COV)
    out = posterior_returns(pi, COV, [])
    assert np.array_equal(out, pi) and out is not pi


def test_bullish_view_lifts_and_bearish_view_lowers_the_asset():
    pi = equilibrium_returns(COV)
    up = posterior_returns(pi, COV, [view(1, pi[1] + 0.05)])
    down = posterior_returns(pi, COV, [view(1, pi[1] - 0.05)])
    assert pi[1] < up[1] < pi[1] + 0.05
    assert pi[1] - 0.05 < down[1] < pi[1]


def test_view_on_one_asset_moves_correlated_assets_in_the_same_direction():
    pi = equilibrium_returns(COV)
    up = posterior_returns(pi, COV, [view(1, pi[1] + 0.05)])
    assert up[0] > pi[0]                       # asset 0 is positively correlated with 1
    assert up[2] == pytest.approx(pi[2])       # asset 2 is uncorrelated: unchanged


def test_confidence_controls_how_far_the_posterior_moves():
    pi = equilibrium_returns(COV)
    q = pi[1] + 0.05
    unsure = posterior_returns(pi, COV, [view(1, q, omega=1.0)])[1]
    sure = posterior_returns(pi, COV, [view(1, q, omega=1e-8)])[1]
    assert unsure == pytest.approx(pi[1], abs=1e-3)
    assert sure == pytest.approx(q, abs=1e-4)


@pytest.mark.parametrize(
    "bad",
    [[view(5, 0.1)], [view(0, 0.1), view(0, 0.2)], [view(0, 0.1, omega=0.0)]],
)
def test_malformed_views_are_rejected(bad):
    with pytest.raises(BlackLittermanError):
        posterior_returns(equilibrium_returns(COV), COV, bad)


def test_sentiment_view_follows_the_sign_and_scale_of_the_score():
    pos = sentiment_view(0, 0.6, 30, prior_return=0.05, asset_vol=0.2)
    neg = sentiment_view(0, -0.6, 30, prior_return=0.05, asset_vol=0.2)
    neutral = sentiment_view(0, 0.0, 30, prior_return=0.05, asset_vol=0.2)
    assert pos.q > 0.05 > neg.q and neutral.q == pytest.approx(0.05)
    assert pos.q - 0.05 == pytest.approx(0.05 - neg.q)
    assert pos.omega > 0 and pos.source == "sentiment"


def test_sentiment_confidence_rises_with_headline_count_and_is_capped():
    cs = [sentiment_confidence(n) for n in (1, 5, 30, 1000)]
    assert cs == sorted(cs) and cs[-1] < SENTIMENT_MAX_CONFIDENCE and cs[0] > 0
    assert sentiment_confidence(0) == 0


def test_more_headlines_make_the_view_less_uncertain():
    few = sentiment_view(0, 0.5, 6, 0.05, 0.2)
    many = sentiment_view(0, 0.5, 60, 0.05, 0.2)
    assert many.omega < few.omega


def test_sentiment_view_input_validation():
    with pytest.raises(BlackLittermanError):
        sentiment_view(0, 1.5, 10, 0.05, 0.2)
    with pytest.raises(BlackLittermanError):
        sentiment_view(0, 0.5, 0, 0.05, 0.2)
    with pytest.raises(BlackLittermanError):
        forecast_view(0, 0.1, 0.0)


def test_combine_views_is_precision_weighted():
    merged = combine_views([view(0, 0.10, omega=0.01), view(0, 0.20, omega=0.03), view(1, 0.05)])
    assert [m.index for m in merged] == [0, 1]
    both = merged[0]
    assert both.q == pytest.approx((0.10 / 0.01 + 0.20 / 0.03) / (1 / 0.01 + 1 / 0.03))
    assert both.omega == pytest.approx(1 / (1 / 0.01 + 1 / 0.03)) and both.omega < 0.01


# ------------------------------------------------------------------ API

def sentiment_doc(ticker, score, n=20, low_sample=False, age_days=0.0):
    return TickerSentiment(
        ticker=ticker, score=score, raw_mean=score, n_headlines=n, n_positive=0, n_negative=0,
        n_neutral=0, dispersion=0.1, low_sample=low_sample, window_days=30,
        model_name="stub", as_of=datetime.now(timezone.utc) - timedelta(days=age_days),
    )


@pytest.fixture
def bl_env(monkeypatch):
    monkeypatch.setattr(opt_service, "get_ohlcv_cached_inr", fake_ohlcv_factory())

    def no_models():
        raise RuntimeError("models not exported")

    monkeypatch.setattr(opt_service, "get_forecast_models", no_models)


async def post_bl(client, lam=2.5):
    return await client.post("/optimize/black-litterman", json={"risk_lambda": lam})


def weights_of(body):
    return {a["ticker"]: a["weight"] for a in body["allocations"]}


async def test_without_sentiment_the_result_equals_the_prior(client, db, bl_env):
    res = await post_bl(client)
    assert res.status_code == 200
    body = res.json()
    assert body["views"] == [] and body["max_abs_shift"] == pytest.approx(0.0, abs=1e-9)
    assert set(body["skipped_views"]) == set(TICKERS)
    assert body["forecast_views_enabled"] is False


async def test_sentiment_views_shift_weights_in_the_right_direction(client, db, bl_env):
    await sent_repo.save_aggregate(db, sentiment_doc("TCS.NS", 0.8))
    await sent_repo.save_aggregate(db, sentiment_doc("INFY.NS", -0.8))
    body = (await post_bl(client)).json()

    shifts = {s["ticker"]: s["shift"] for s in body["weight_shifts"]}
    assert shifts["TCS.NS"] > 0 > shifts["INFY.NS"]
    assert body["max_abs_shift"] > 0.001                    # measurably different from no views
    assert {v["ticker"] for v in body["views"]} == {"TCS.NS", "INFY.NS"}
    tcs = next(v for v in body["views"] if v["ticker"] == "TCS.NS")
    assert tcs["posterior_return"] > tcs["prior_return"] and tcs["sentiment_score"] == 0.8


async def test_allocation_satisfies_all_constraints(client, db, bl_env):
    for t, s in zip(TICKERS, [0.9, -0.9, 0.5, -0.5, 0.2, -0.2, 0.7, -0.7]):
        await sent_repo.save_aggregate(db, sentiment_doc(t, s))
    w = np.array(list(weights_of((await post_bl(client)).json()).values()))
    assert w.sum() == pytest.approx(1.0, abs=1e-5) and (w >= -1e-9).all()
    assert (w <= MAX_SINGLE_ASSET_WEIGHT + 1e-6).all()


async def test_low_sample_and_missing_headline_tickers_get_no_view(client, db, bl_env):
    await sent_repo.save_aggregate(db, sentiment_doc("SPY", 0.9, n=3, low_sample=True))
    await sent_repo.save_aggregate(db, sentiment_doc("QQQ", None, n=0, low_sample=True))
    body = (await post_bl(client)).json()
    assert body["views"] == []
    assert "too few" in body["skipped_views"]["SPY"]
    assert "no headlines" in body["skipped_views"]["QQQ"]


async def test_views_are_deterministic(client, db, bl_env):
    await sent_repo.save_aggregate(db, sentiment_doc("GLD", -0.4, n=30))
    assert (await post_bl(client)).json() == (await post_bl(client)).json()


async def test_stronger_sentiment_gives_a_larger_shift(client, db, bl_env):
    await sent_repo.save_aggregate(db, sentiment_doc("QQQ", 0.2))
    small = (await post_bl(client)).json()["max_abs_shift"]
    await sent_repo.save_aggregate(db, sentiment_doc("QQQ", 0.9))
    large = (await post_bl(client)).json()["max_abs_shift"]
    assert large > small > 0


async def test_forecast_views_stay_off_when_forecaster_has_no_skill(client, db, monkeypatch):
    monkeypatch.setattr(opt_service, "get_ohlcv_cached_inr", fake_ohlcv_factory())
    monkeypatch.setattr(opt_service, "get_forecast_models", lambda: type("M", (), {"meta_has_skill": False})())

    async def must_not_run(*a, **k):
        raise AssertionError("forecast_tickers must not be called without skill")

    monkeypatch.setattr(opt_service, "forecast_tickers", must_not_run)
    body = (await post_bl(client)).json()
    assert body["forecast_views_enabled"] is False
    assert any("no cross-validated skill" in n for n in body["notes"])


async def test_invalid_risk_lambda_is_422(client, db, bl_env):
    assert (await post_bl(client, lam=0)).status_code == 422


async def test_stale_sentiment_gets_no_view(client, db, bl_env):
    await sent_repo.save_aggregate(db, sentiment_doc("TCS.NS", 0.8, age_days=6))
    await sent_repo.save_aggregate(db, sentiment_doc("INFY.NS", -0.8))
    body = (await post_bl(client)).json()
    assert "stale" in body["skipped_views"]["TCS.NS"]
    assert {v["ticker"] for v in body["views"]} == {"INFY.NS"}


# ------------------------------------------- Step 8.2d: bad-tick repair in the live path

def spiked_ohlcv(ticker_to_spike="TCS.NS", at=200):
    """The standard fake feed, with a one-day -90% tick that snaps back (a provider glitch)."""
    base = fake_ohlcv_factory()

    async def fake(db, ticker, years):
        resp = await base(db, ticker, years)
        if ticker == ticker_to_spike:
            bar = resp.bars[at]
            resp.bars[at] = type(bar)(date=bar.date, adj_close=bar.adj_close * 0.1)
        return resp

    return fake


async def test_corrupt_tick_is_removed_reported_and_does_not_poison_risk(client, db, bl_env, monkeypatch):
    clean = (await post_bl(client)).json()

    monkeypatch.setattr(opt_service, "get_ohlcv_cached_inr", spiked_ohlcv())
    spiked = (await post_bl(client)).json()

    assert any("corrupt price tick" in n and "TCS.NS" in n for n in spiked["notes"])
    assert not any("corrupt price tick" in n for n in clean["notes"])
    # Without repair a -90% day would multiply TCS variance many times over; with it the
    # result stays essentially the clean one.
    assert spiked["expected_variance"] == pytest.approx(clean["expected_variance"], rel=0.05)


async def test_genuine_crash_that_does_not_reverse_is_kept(client, db, bl_env, monkeypatch):
    base = fake_ohlcv_factory()

    async def crash(db, ticker, years):
        resp = await base(db, ticker, years)
        if ticker == "TCS.NS":   # a permanent -30% drop is real information, not a glitch
            for i in range(200, len(resp.bars)):
                bar = resp.bars[i]
                resp.bars[i] = type(bar)(date=bar.date, adj_close=bar.adj_close * 0.7)
        return resp

    monkeypatch.setattr(opt_service, "get_ohlcv_cached_inr", crash)
    body = (await post_bl(client)).json()
    assert not any("corrupt price tick" in n for n in body["notes"])


async def test_prior_uses_the_reference_mix_not_equal_weights(client, db, bl_env):
    """With no views the prior weights equal Markowitz on pi = delta*Sigma*w_reference."""
    from modules.market_data import reference_weights
    from modules.optimization.internal.black_litterman import equilibrium_returns
    from modules.optimization.internal.solver import solve_markowitz
    from tests.test_optimization import stats

    _aligned, _mean, cov = stats()
    expected = solve_markowitz(equilibrium_returns(cov, reference_weights(TICKERS)), cov, 2.5).weights
    equal_prior = solve_markowitz(equilibrium_returns(cov), cov, 2.5).weights
    assert abs(expected - equal_prior).max() > 0.01  # the choice of prior is not cosmetic

    body = (await post_bl(client)).json()
    got = {s["ticker"]: s["prior_weight"] for s in body["weight_shifts"]}
    for ticker, w in zip(TICKERS, expected):
        assert got[ticker] == pytest.approx(float(w), abs=1e-4)
    assert any("reference mix" in n for n in body["notes"])


# ----------------------------------------------------------------- risk-free rate

def test_adding_the_risk_free_rate_cannot_change_the_weights():
    """The rate shifts every expected return equally, so a fully invested optimum is unchanged."""
    from modules.market_data import reference_weights
    from modules.optimization.internal.black_litterman import equilibrium_returns
    from modules.optimization.internal.constants import RISK_FREE_RATE
    from modules.optimization.internal.solver import solve_markowitz
    from tests.test_optimization import stats

    _aligned, _mean, cov = stats()
    excess = equilibrium_returns(cov, reference_weights(TICKERS))
    for lam in (1.2, 2.5, 4.0):
        a = solve_markowitz(excess, cov, lam).weights
        b = solve_markowitz(excess + RISK_FREE_RATE, cov, lam).weights
        assert abs(a - b).max() < 1e-5


async def test_return_assumptions_are_excess_returns_plus_the_stated_rate(db, bl_env):
    from modules.market_data import reference_weights
    from modules.optimization import get_return_assumptions
    from modules.optimization.internal.black_litterman import equilibrium_returns
    from modules.optimization.internal.constants import RISK_FREE_RATE
    from tests.test_optimization import stats

    assert 0.04 <= RISK_FREE_RATE <= 0.09  # a stated rupee rate, not zero and not absurd
    _aligned, _mean, cov = stats()
    got = await get_return_assumptions(db, 5)
    assert got.n_views == 0
    expected = equilibrium_returns(cov, reference_weights(TICKERS)) + RISK_FREE_RATE
    assert got.expected_returns == pytest.approx(expected, abs=1e-4)
    assert (got.expected_returns > RISK_FREE_RATE).all()


async def test_black_litterman_response_reports_total_return_and_says_so(client, db, bl_env):
    from modules.optimization.internal.constants import RISK_FREE_RATE

    body = (await post_bl(client)).json()
    assert any("risk-free" in n for n in body["notes"])
    # weights are those of the excess-return problem; the reported return is that plus the rate
    w = np.array([a["weight"] for a in body["allocations"]])
    assert body["expected_return"] > RISK_FREE_RATE
    assert w.sum() == pytest.approx(1.0, abs=1e-4)
