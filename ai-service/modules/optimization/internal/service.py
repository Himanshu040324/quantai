"""
Orchestration layer: pulls cached OHLCV bars for the ticker universe
via market_data's public contract (never its internal/), converts
each to a log-return series, aligns them, computes the annualized
covariance matrix / raw scenario matrix, and runs the CVXPY solvers
(Markowitz, frontier sweep, CVaR) against it.

Mirrors market_data/internal/service.py's role — router.py stays a
thin HTTP layer, this is where the actual pipeline logic lives.
"""
import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from motor.motor_asyncio import AsyncIOMotorDatabase

from modules.forecasting import forecast_tickers, get_forecast_models
from modules.market_data import (
    TICKER_UNIVERSE,
    PriceRepair,
    describe_repairs,
    get_ohlcv_cached_inr,
    reference_weights,
    repair_universe_spikes,
)
from modules.optimization.internal.black_litterman import (
    View,
    combine_views,
    equilibrium_returns,
    forecast_view,
    posterior_returns,
    sentiment_view,
)
from modules.optimization.internal.constants import (
    BL_MARKET_DELTA,
    BL_TAU,
    CVAR_CONFIDENCE_LEVEL,
    RISK_FREE_RATE,
)
from modules.optimization.internal.covariance import (
    align_returns,
    compute_annualized_stats,
    to_scenario_matrix,
)
from modules.optimization.internal.cvar_solver import solve_min_cvar
from modules.optimization.internal.frontier import compute_frontier
from modules.optimization.internal.returns import bars_to_price_series, price_series_to_log_returns
from modules.optimization.internal.schemas import (
    AssetAllocation,
    BlackLittermanResponse,
    ViewInfo,
    WeightShift,
    CovarianceMatrixResponse,
    CvarResponse,
    FrontierPoint,
    FrontierResponse,
    OptimizeResponse,
)
from modules.optimization.internal.risk_parity import risk_parity_weights
from modules.optimization.internal.solver import SolverResult, solve_markowitz, solve_min_variance
from modules.sentiment import get_ticker_sentiment_score

MIN_VIEW_HEADLINES = 5  # mirrors the sentiment module's low-sample threshold

logger = logging.getLogger("quantai.optimization.service")


@dataclass(frozen=True)
class ReturnAssumptions:
    """Public output contract consumed by the simulation module.

    expected_returns are the Black-Litterman posterior excess returns PLUS the stated risk-free
    rate (annual, arithmetic, total return);
    covariance is the annualised sample covariance of daily log returns. When no
    views apply the posterior equals the equilibrium prior - callers should say so.
    """

    tickers: list[str]
    expected_returns: np.ndarray
    covariance: np.ndarray
    historical_mean_returns: np.ndarray
    n_views: int
    notes: list[str]
    excluded_tickers: list[str]


async def _get_aligned_stats_ex(db: AsyncIOMotorDatabase, years: int):
    """
    Shared pipeline: fetch cached bars for the universe -> remove corrupt provider
    ticks -> log returns -> align -> annualized mean/covariance inputs.

    The repair is conservative (only a big one-day move that fully reverses within
    days) and is reported, so a fake -90% day cannot poison the covariance. Returns
    (aligned returns, excluded tickers, repairs).
    """
    returns_by_ticker = {}
    raw_prices = {}

    for ticker in TICKER_UNIVERSE:
        response = await get_ohlcv_cached_inr(db, ticker, years)
        raw_prices[ticker] = bars_to_price_series(response.bars)
        logger.info(
            "Fetched %d bars for %s (source=%s)", response.bar_count, ticker, response.source
        )
    repaired, repairs, _kept = repair_universe_spikes(raw_prices)
    for ticker, prices in repaired.items():
        returns_by_ticker[ticker] = price_series_to_log_returns(prices)
    if repairs:
        logger.warning("Removed corrupt price ticks: %s", describe_repairs(repairs))

    aligned, excluded = align_returns(returns_by_ticker)
    return aligned, excluded, repairs


async def _get_aligned_stats(db: AsyncIOMotorDatabase, years: int):
    """Same as `_get_aligned_stats_ex` for callers that do not report repairs."""
    aligned, excluded, _repairs = await _get_aligned_stats_ex(db, years)
    return aligned, excluded


def _repair_note(repairs: list[PriceRepair]) -> list[str]:
    if not repairs:
        return []
    return [
        f"Data repair: {len(repairs)} corrupt price tick(s) from the data provider were removed "
        f"before computing risk ({describe_repairs(repairs)})."
    ]


def _to_allocations(included_tickers: list[str], result: SolverResult) -> list[AssetAllocation]:
    return [
        AssetAllocation(ticker=ticker, weight=round(float(weight), 6))
        for ticker, weight in zip(included_tickers, result.weights)
    ]


async def compute_covariance_matrix(
    db: AsyncIOMotorDatabase, years: int = 5
) -> CovarianceMatrixResponse:
    aligned, excluded = await _get_aligned_stats(db, years)

    if aligned.empty:
        logger.warning("No aligned return data available across universe")
        return CovarianceMatrixResponse(
            tickers=[], covariance=[], mean_returns=[], observation_count=0, excluded_tickers=excluded
        )

    mean_returns, cov_matrix = compute_annualized_stats(aligned)
    included_tickers = list(aligned.columns)

    return CovarianceMatrixResponse(
        tickers=included_tickers,
        covariance=cov_matrix.tolist(),
        mean_returns=mean_returns.tolist(),
        observation_count=len(aligned),
        excluded_tickers=excluded,
    )


async def compute_optimal_allocation(
    db: AsyncIOMotorDatabase, risk_lambda: float, years: int = 5
) -> OptimizeResponse:
    aligned, excluded = await _get_aligned_stats(db, years)

    if aligned.empty:
        raise ValueError("No aligned return data available — cannot optimize")

    mean_returns, cov_matrix = compute_annualized_stats(aligned)
    included_tickers = list(aligned.columns)

    result = solve_markowitz(mean_returns, cov_matrix, risk_lambda)

    return OptimizeResponse(
        allocations=_to_allocations(included_tickers, result),
        expected_return=result.expected_return,
        expected_variance=result.expected_variance,
        risk_lambda=risk_lambda,
        excluded_tickers=excluded,
    )


async def compute_efficient_frontier(
    db: AsyncIOMotorDatabase, risk_lambda: float, years: int = 5, num_points: int = 25
) -> FrontierResponse:
    aligned, excluded = await _get_aligned_stats(db, years)

    if aligned.empty:
        raise ValueError("No aligned return data available — cannot compute frontier")

    mean_returns, cov_matrix = compute_annualized_stats(aligned)
    included_tickers = list(aligned.columns)

    frontier_results = compute_frontier(mean_returns, cov_matrix, num_points=num_points)
    frontier_points = [
        FrontierPoint(
            target_return=result.expected_return,
            expected_variance=result.expected_variance,
            allocations=_to_allocations(included_tickers, result),
        )
        for result in frontier_results
    ]

    recommended_result = solve_markowitz(mean_returns, cov_matrix, risk_lambda)
    recommended = OptimizeResponse(
        allocations=_to_allocations(included_tickers, recommended_result),
        expected_return=recommended_result.expected_return,
        expected_variance=recommended_result.expected_variance,
        risk_lambda=risk_lambda,
        excluded_tickers=excluded,
    )

    return FrontierResponse(
        tickers=included_tickers,
        frontier=frontier_points,
        recommended=recommended,
        excluded_tickers=excluded,
    )


async def compute_cvar_allocation(
    db: AsyncIOMotorDatabase, risk_lambda: float, years: int = 5
) -> CvarResponse:
    """
    Minimizes CVaR independently — no return target, no coupling to the
    Markowitz recommendation. This was originally chained to Markowitz's
    target return for "comparability," but that coupling left CVaR's LP
    with almost no freedom to choose a different allocation (the return
    constraint pinned it close to the Markowitz solution) — confirmed via
    manual verification showing identical allocations across strategies.
    CVaR now answers its own well-posed question (minimum tail risk),
    the same way Markowitz answers its own (max risk-adjusted return);
    the two are compared side by side in the UI, not coupled internally.

    risk_lambda is still accepted on the request for interface symmetry
    with /optimize (and in case a future phase wants it), but is unused
    by this solve path.
    """
    aligned, excluded = await _get_aligned_stats(db, years)

    if aligned.empty:
        raise ValueError("No aligned return data available — cannot optimize")

    mean_returns, cov_matrix = compute_annualized_stats(aligned)
    scenario_matrix = to_scenario_matrix(aligned)
    included_tickers = list(aligned.columns)

    cvar_result, cvar_value = solve_min_cvar(scenario_matrix, mean_returns, cov_matrix)

    return CvarResponse(
        allocations=_to_allocations(included_tickers, cvar_result),
        expected_return=cvar_result.expected_return,
        expected_variance=cvar_result.expected_variance,
        cvar=cvar_value,
        confidence_level=CVAR_CONFIDENCE_LEVEL,
        excluded_tickers=excluded,
    )


async def _collect_views(
    db: AsyncIOMotorDatabase,
    tickers: list[str],
    prior: np.ndarray,
    vols: np.ndarray,
    years: int,
) -> tuple[list[View], dict[str, str], dict[str, tuple[float | None, int | None]], bool, list[str]]:
    """Sentiment views always; forecast views only when the ML forecaster has
    demonstrated skill (otherwise it would feed the optimizer an uninformative
    constant dressed up as a forecast)."""
    views: list[View] = []
    skipped: dict[str, str] = {}
    sentiment_meta: dict[str, tuple[float | None, int | None]] = {}
    notes: list[str] = []

    for i, ticker in enumerate(tickers):
        s = await get_ticker_sentiment_score(db, ticker)
        if s is None:
            skipped[ticker] = "no sentiment stored (run scripts.score_sentiment)"
        elif s.score is None or s.n_headlines == 0:
            skipped[ticker] = "no headlines in the last 30 days"
        elif s.stale:
            skipped[ticker] = (
                f"sentiment is {s.age_days:.0f} days old: stale "
                "(refresh with scripts.score_sentiment --refresh-news)"
            )
        elif s.low_sample or s.n_headlines < MIN_VIEW_HEADLINES:
            skipped[ticker] = f"only {s.n_headlines} headlines: too few for a view"
        else:
            views.append(sentiment_view(i, s.score, s.n_headlines, float(prior[i]), float(vols[i])))
            sentiment_meta[ticker] = (s.score, s.n_headlines)

    forecast_enabled = False
    try:
        models = get_forecast_models()
        if models.meta_has_skill:
            forecast_enabled = True
            response = await forecast_tickers(db, tickers, years, models)
            error_annual = models.residual_std * 252 / 20
            for result in response.results:
                if result.status == "ok" and result.forecast.return_source == "meta_model":
                    views.append(
                        forecast_view(
                            tickers.index(result.ticker),
                            result.forecast.expected_return_annualised,
                            error_annual,
                        )
                    )
        else:
            notes.append(
                "Forecast views disabled: the meta-model showed no cross-validated skill "
                "over the historical mean."
            )
    except Exception as exc:  # noqa: BLE001 - models not exported must not break sentiment-only BL
        logger.warning("forecast views unavailable: %s", exc)
        notes.append(f"Forecast views unavailable: {exc}")

    return combine_views(views), skipped, sentiment_meta, forecast_enabled, notes


async def get_return_assumptions(db: AsyncIOMotorDatabase, years: int = 5) -> ReturnAssumptions:
    """Black-Litterman posterior returns + covariance for the aligned universe."""
    aligned, excluded, repairs = await _get_aligned_stats_ex(db, years)
    if aligned.empty:
        raise ValueError("No aligned return data available - cannot build return assumptions")

    historical_mean, cov_matrix = compute_annualized_stats(aligned)
    tickers = list(aligned.columns)
    prior = equilibrium_returns(cov_matrix, reference_weights(tickers))
    views, _skipped, _meta, _forecast_enabled, notes = await _collect_views(
        db, tickers, prior, np.sqrt(np.diag(cov_matrix)), years
    )
    posterior = posterior_returns(prior, cov_matrix, views)
    return ReturnAssumptions(
        tickers=tickers,
        expected_returns=posterior + RISK_FREE_RATE,
        covariance=cov_matrix,
        historical_mean_returns=historical_mean,
        n_views=len(views),
        notes=notes + _repair_note(repairs),
        excluded_tickers=excluded,
    )


async def compute_black_litterman_allocation(
    db: AsyncIOMotorDatabase, risk_lambda: float, years: int = 5
) -> BlackLittermanResponse:
    aligned, excluded, repairs = await _get_aligned_stats_ex(db, years)
    if aligned.empty:
        raise ValueError("No aligned return data available — cannot optimize")

    historical_mean, cov_matrix = compute_annualized_stats(aligned)
    tickers = list(aligned.columns)
    vols = np.sqrt(np.diag(cov_matrix))

    prior = equilibrium_returns(cov_matrix, reference_weights(tickers))
    views, skipped, sentiment_meta, forecast_enabled, notes = await _collect_views(
        db, tickers, prior, vols, years
    )
    posterior = posterior_returns(prior, cov_matrix, views)

    bl = solve_markowitz(posterior, cov_matrix, risk_lambda)
    no_views = solve_markowitz(prior, cov_matrix, risk_lambda)
    historical = solve_markowitz(historical_mean, cov_matrix, risk_lambda)

    view_infos = [
        ViewInfo(
            ticker=tickers[v.index],
            source=v.source,
            prior_return=float(prior[v.index]) + RISK_FREE_RATE,
            view_return=float(v.q) + RISK_FREE_RATE,
            posterior_return=float(posterior[v.index]) + RISK_FREE_RATE,
            view_std=float(np.sqrt(v.omega)),
            sentiment_score=sentiment_meta.get(tickers[v.index], (None, None))[0],
            n_headlines=sentiment_meta.get(tickers[v.index], (None, None))[1],
        )
        for v in views
    ]
    shifts = [
        WeightShift(
            ticker=t,
            prior_weight=round(float(no_views.weights[i]), 6),
            bl_weight=round(float(bl.weights[i]), 6),
            shift=round(float(bl.weights[i] - no_views.weights[i]), 6),
            historical_weight=round(float(historical.weights[i]), 6),
        )
        for i, t in enumerate(tickers)
    ]
    notes.append(
        "Equilibrium prior uses a stated asset-class reference mix as the market portfolio "
        "(30% India equity, 20% US equity, 15% international equity, 25% government bonds, "
        "10% gold, split equally inside each class), because market-cap weights do not exist "
        "for ETFs and indices. It is an assumption, not a measurement."
    )
    notes.append(
        f"Expected returns are the equilibrium (excess) returns plus an assumed risk-free rate of "
        f"{RISK_FREE_RATE:.1%} a year. The rate is a stated assumption; it shifts every asset's expected "
        "return equally and does not change the allocation."
    )
    notes.append(
        "All figures are in rupees: US-listed assets are converted with the daily USD/INR "
        "rate, so currency moves count as return and risk."
    )
    notes.extend(_repair_note(repairs))

    return BlackLittermanResponse(
        allocations=_to_allocations(tickers, bl),
        expected_return=bl.expected_return + RISK_FREE_RATE,
        expected_variance=bl.expected_variance,
        risk_lambda=risk_lambda,
        tau=BL_TAU,
        market_delta=BL_MARKET_DELTA,
        views=view_infos,
        skipped_views=skipped,
        weight_shifts=shifts,
        max_abs_shift=max((abs(s.shift) for s in shifts), default=0.0),
        forecast_views_enabled=forecast_enabled,
        notes=notes,
        excluded_tickers=excluded,
    )


TRADING_DAYS = 252
EWMA_LAMBDA = 0.94


def _ewma_covariance(aligned: pd.DataFrame, sample_cov: np.ndarray) -> np.ndarray:
    """Sample correlations rescaled to EWMA volatilities (annualised), using only window data."""
    r = aligned.to_numpy()
    var = np.zeros(r.shape[1])
    var[:] = r[: min(20, len(r))].var(axis=0)
    for row in r:
        var = EWMA_LAMBDA * var + (1 - EWMA_LAMBDA) * row**2
    ewma_sd = np.sqrt(var * TRADING_DAYS)
    sd = np.sqrt(np.diag(sample_cov))
    corr = sample_cov / np.outer(sd, sd)
    return corr * np.outer(ewma_sd, ewma_sd)


POINT_IN_TIME_MODES = ("equilibrium", "historical", "min_cvar", "min_variance", "risk_parity")


def point_in_time_weights(
    prices_by_ticker: dict[str, pd.Series],
    as_of: pd.Timestamp,
    lookback_days: int,
    risk_lambda: float,
    mode: str,
    *,
    reference_mix: dict[str, float] | None = None,
    delta: float | str = BL_MARKET_DELTA,
    vol_source: str = "sample",
    risk_free: float = 0.0,
) -> dict[str, float]:
    """Optimal weights using ONLY prices dated on or before `as_of` (walk-forward safe).

    Keyword options exist for the sensitivity study (defaults = production):
      reference_mix  BL reference weights per ticker (default: the stated asset-class mix)
      delta          BL risk aversion of the reference investor, or "calibrated": estimated in the
                     window as (reference-mix mean return - risk_free) / its variance, clipped to [0.5, 10]
      vol_source     "sample" or "ewma" (RiskMetrics lambda 0.94 volatilities with the window's
                     sample correlations; a causal stand-in for a volatility forecast)
      risk_free      added to every expected return; cannot change budget-constrained weights

    mode "equilibrium": Black-Litterman with no views, i.e. the prior pi = delta*Sigma*w_eq,
    which is what the live platform serves whenever sentiment views are absent (history of
    headlines does not exist, so a backtest cannot include them).
    mode "historical": Markowitz on the trailing sample mean (the Phase 3 optimizer).
    mode "min_cvar": the platform's CVaR optimizer (minimum 95% historical CVaR of daily returns).
    mode "min_variance": minimum variance under the same 25% cap (a baseline; uses no returns).
    mode "risk_parity": equal risk contribution, uncapped (a baseline; uses no returns).
    Estimation reuses the production pipeline: per-ticker log returns, inner-joined, then
    annualised sample mean/covariance.
    """
    if mode not in POINT_IN_TIME_MODES:
        raise ValueError(f"unknown mode: {mode}")
    window_start = as_of - pd.Timedelta(days=lookback_days)
    returns = {}
    for ticker, series in prices_by_ticker.items():
        visible = series[(series.index <= as_of) & (series.index > window_start)].dropna()
        returns[ticker] = price_series_to_log_returns(visible)
    aligned, excluded = align_returns(returns)
    if excluded or aligned.empty or len(aligned) < 30:
        raise ValueError(f"insufficient history at {as_of.date()} (excluded: {excluded})")
    historical_mean, covariance = compute_annualized_stats(aligned)
    if vol_source == "ewma":
        covariance = _ewma_covariance(aligned, covariance)
    elif vol_source != "sample":
        raise ValueError(f"unknown vol_source: {vol_source}")
    if mode == "risk_parity":
        weights = risk_parity_weights(covariance)
        return {t: float(w) for t, w in zip(aligned.columns, weights)}
    if mode == "min_variance":
        result = solve_min_variance(historical_mean, covariance)
        return {t: float(w) for t, w in zip(aligned.columns, result.weights)}
    if mode == "min_cvar":
        result, _cvar = solve_min_cvar(to_scenario_matrix(aligned), historical_mean, covariance)
        return {t: float(w) for t, w in zip(aligned.columns, result.weights)}
    cols = list(aligned.columns)
    if mode == "equilibrium":
        ref = (
            reference_weights(cols)
            if reference_mix is None
            else np.array([reference_mix[t] for t in cols], dtype=float) / sum(reference_mix[t] for t in cols)
        )
        if delta == "calibrated":
            log_ret = aligned.to_numpy() @ ref
            d = (log_ret.mean() * TRADING_DAYS - risk_free) / (log_ret.var(ddof=1) * TRADING_DAYS)
            delta_value = float(np.clip(d, 0.5, 10.0))
        else:
            delta_value = float(delta)
        mean = equilibrium_returns(covariance, ref, delta_value)
    else:
        mean = historical_mean
    result = solve_markowitz(mean + risk_free, covariance, risk_lambda)
    return {t: float(w) for t, w in zip(aligned.columns, result.weights)}
