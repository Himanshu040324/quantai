"""
Orchestration for POST /backtest: prices (market_data public contract) -> walk-forward runs of
eight strategies -> metrics + paired bootstrap comparisons.

Strategies (all long-only, identical dates, window and costs, monthly rebalance):
  platform     - the allocation the app serves: Black-Litterman with no views (equilibrium prior)
  historical   - the Phase 3 Markowitz on the trailing historical mean
  min_cvar     - the platform's CVaR optimizer (25% cap)
  min_variance - minimum variance (25% cap), a risk-only baseline
  risk_parity  - equal risk contribution (uncapped), a risk-only baseline
  sixty_forty  - 60% equities / 40% Treasuries
  equal        - 1/N
  benchmark    - the Sensex index bought once and held
"""
import logging
from datetime import date

import numpy as np
import pandas as pd
from motor.motor_asyncio import AsyncIOMotorDatabase

from modules.backtest.internal.constants import (
    BENCHMARK_TICKER,
    EQUITY_CURVE_BASE,
    HISTORY_START,
    MAX_FFILL_DAYS,
    TRADING_DAYS_PER_YEAR,
)
from modules.backtest.internal.engine import (
    BacktestError,
    StrategyRun,
    month_end_dates,
    run_strategy,
)
from modules.backtest.internal.metrics import (
    annual_volatility,
    cagr,
    calendar_year_returns,
    drawdown_series,
    expected_shortfall,
    max_drawdown,
    paired_bootstrap_difference,
    sharpe,
    sortino,
    time_under_water,
    total_return,
    wealth_curve,
    worst_full_year,
)
from modules.backtest.internal.schemas import (
    BacktestRequest,
    BacktestResponse,
    Comparison,
    CurvePoint,
    Metrics,
    StrategyResult,
)
from modules.market_data import (
    TICKER_UNIVERSE,
    PriceRepair,
    asset_class_of,
    describe_kept,
    describe_repairs,
    get_ohlcv_range_inr,
    repair_universe_spikes,
)
from modules.optimization import point_in_time_weights

logger = logging.getLogger("quantai.backtest.service")

NOTES = [
    "Each month the strategy is rebuilt using only prices up to that day (a rolling estimation "
    "window) and held until the next month-end. Nothing is fitted on the test period.",
    "The platform strategy here uses NO sentiment views: headlines exist only for the last ~30 "
    "days, so sentiment cannot be backtested. The ML return forecaster showed no skill and is "
    "switched off in production, so this is the allocation the app serves, minus sentiment.",
    "The ML volatility models are evaluated separately in the walk-forward volatility report; they "
    "do not drive the allocation (the production gate serves persistence volatility).",
    "Everything is in rupees: US-listed assets (ETFs for US and international equity, bonds and gold) "
    "are converted with the daily USD/INR rate, so currency moves count as return and risk. Part of "
    "the diversification benefit of bonds and gold over this period is the rupee falling against the "
    "dollar; a local-currency version is measured in a later chunk.",
    "The universe follows a written selection rule (broad, liquid, history from before 2008). The "
    "eight Indian single stocks are today's large caps that were already listed in 2005, so "
    "survivorship bias remains for them; it flatters every strategy that holds them equally. The "
    "Black-Litterman prior uses a stated asset-class reference mix (30% India equity, 20% US, 15% "
    "international, 25% bonds, 10% gold) because market-cap weights do not exist for ETFs and indices.",
    "The benchmark is the Sensex PRICE index, which omits about 1% a year of dividends, so it is "
    "understated.",
    "Transaction costs are a flat charge on turnover. No taxes, slippage or dividends beyond what "
    "adjusted prices contain. Past performance does not predict future returns.",
    "Intervals are 95% paired moving-block bootstrap intervals over daily returns. If an interval "
    "contains zero the strategies are not statistically distinguishable on this sample.",
]


async def _load_prices(
    db: AsyncIOMotorDatabase, end: date
) -> tuple[dict[str, pd.Series], list[PriceRepair]]:
    raw_prices: dict[str, pd.Series] = {}
    for ticker in TICKER_UNIVERSE:
        response = await get_ohlcv_range_inr(db, ticker, HISTORY_START, end)
        if not response.bars:
            raise BacktestError(f"no price history for {ticker}")
        raw = pd.Series(
            [bar.adj_close for bar in response.bars],
            index=pd.DatetimeIndex([bar.date for bar in response.bars]),
        ).sort_index()
        raw_prices[ticker] = raw
    prices, repairs, kept = repair_universe_spikes(raw_prices)
    if kept:
        logger.info("Kept market-wide spikes: %s", describe_kept(kept))
    return prices, repairs


def _repair_notes(repairs: list[PriceRepair]) -> list[str]:
    if not repairs:
        return ["Data check: no corrupt price ticks were found in the price history."]
    spans = describe_repairs(repairs)
    return [
        f"Data repair: {len(repairs)} corrupt price tick(s) from the data provider were removed "
        f"(a one-day move of 10%+ that fully reversed within 5 sessions and that no other asset "
        f"moved with): {spans}. Left in, one such tick shows a fake 90% crash and distorts every "
        "covariance window containing it. Moves the rest of the market shared (e.g. 2008, "
        "March 2020) are real and were kept."
    ]


EQUITY_CLASSES = ("india_equity", "us_equity", "intl_equity")
SIXTY_FORTY_EQUITY = 0.60


def sixty_forty_weights(tickers: list[str]) -> dict[str, float]:
    """60% split equally over the equity assets, 40% equally over the bonds; other classes get 0."""
    equities = [t for t in tickers if asset_class_of(t) in EQUITY_CLASSES]
    bonds = [t for t in tickers if asset_class_of(t) == "bonds"]
    if not equities or not bonds:
        raise BacktestError("60/40 needs at least one equity and one bond asset")
    weights = {t: 0.0 for t in tickers}
    weights.update({t: SIXTY_FORTY_EQUITY / len(equities) for t in equities})
    weights.update({t: (1.0 - SIXTY_FORTY_EQUITY) / len(bonds) for t in bonds})
    return weights


def _union_frame(prices: dict[str, pd.Series]) -> pd.DataFrame:
    """Common calendar; a market holiday carries the last price (a zero return that day)."""
    frame = pd.DataFrame(prices).sort_index().ffill(limit=MAX_FFILL_DAYS)
    return frame.dropna(how="any")


def _metrics(run: StrategyRun, risk_free: float) -> Metrics:
    r = run.daily_returns
    mdd = max_drawdown(r)
    growth = cagr(r)
    sh, so = sharpe(r, risk_free), sortino(r, risk_free)
    steady = run.turnovers[1:]  # first entry is the initial purchase from cash
    worst = worst_full_year(r)
    longest_uw, share_uw = time_under_water(r)
    return Metrics(
        total_return=total_return(r),
        cagr=growth,
        annual_volatility=annual_volatility(r),
        sharpe=None if np.isnan(sh) else sh,
        sortino=None if np.isnan(so) else so,
        max_drawdown=mdd,
        calmar=growth / abs(mdd) if mdd < 0 else None,
        avg_turnover=float(np.mean(steady)) if steady else 0.0,
        total_cost_drag=run.cost_drag,
        cvar_95_daily=expected_shortfall(r, 0.95),
        worst_year=worst[0] if worst else None,
        worst_year_return=worst[1] if worst else None,
        longest_underwater_days=longest_uw,
        share_days_underwater=share_uw,
    )


def _curve(run: StrategyRun) -> list[CurvePoint]:
    r = run.daily_returns
    wealth = wealth_curve(r) * EQUITY_CURVE_BASE
    dd = drawdown_series(r)
    month_ends = pd.Series(r.index, index=r.index).groupby([r.index.year, r.index.month]).last()
    points = [
        CurvePoint(date=d.date(), value=float(wealth.loc[d]), drawdown=float(dd.loc[d]))
        for d in month_ends
    ]
    start = r.index[0] - pd.Timedelta(days=1)
    return [CurvePoint(date=start.date(), value=EQUITY_CURVE_BASE, drawdown=0.0)] + points


def _verdict(diff: float, lo: float, hi: float) -> str:
    if lo > 0:
        return "better"
    if hi < 0:
        return "worse"
    return "indistinguishable"


def _comparison(
    rec: StrategyRun,
    other: StrategyRun,
    other_name: str,
    risk_free: float,
    subject: str = "the platform allocation",
) -> Comparison:
    both = pd.concat([rec.daily_returns, other.daily_returns], axis=1, join="inner").dropna()
    result = paired_bootstrap_difference(both.iloc[:, 0].to_numpy(), both.iloc[:, 1].to_numpy(), risk_free)
    sh, sh_lo, sh_hi = result["sharpe"]
    ar, ar_lo, ar_hi = result["annual_return"]
    verdict = _verdict(sh, sh_lo, sh_hi)
    wording = {
        "better": "has a higher Sharpe ratio, and the interval excludes zero",
        "worse": "has a lower Sharpe ratio, and the interval excludes zero",
        "indistinguishable": "differs in Sharpe ratio, but the interval includes zero, so the gap "
        "could be luck",
    }[verdict]
    return Comparison(
        versus_id="",
        versus_name=other_name,
        sharpe_difference=sh,
        sharpe_ci_low=sh_lo,
        sharpe_ci_high=sh_hi,
        annual_return_difference=ar,
        annual_return_ci_low=ar_lo,
        annual_return_ci_high=ar_hi,
        verdict=verdict,
        summary=f"Versus {other_name}, {subject} {wording}.",
    )


async def run_backtest(db: AsyncIOMotorDatabase, request: BacktestRequest) -> BacktestResponse:
    prices, repairs = await _load_prices(db, date.today())
    return backtest_from_prices(prices, repairs, request)


def backtest_from_prices(
    prices: dict[str, pd.Series], repairs: list[PriceRepair], request: BacktestRequest
) -> BacktestResponse:
    """The whole walk-forward comparison on already-loaded (and repaired) INR prices.

    Pure and synchronous, so the offline reproduction (scripts.backtest_main) can run it on a
    frozen snapshot and get exactly what the API would return for the same prices.
    """
    if BENCHMARK_TICKER not in prices:
        raise BacktestError(f"benchmark {BENCHMARK_TICKER} missing from the universe")
    frame = _union_frame(prices)
    if frame.empty:
        raise BacktestError("no common trading history across the universe")

    lookback_days = request.lookback_years * 365
    first_allowed = frame.index[0] + pd.Timedelta(days=lookback_days)
    rebalances = month_end_dates(frame.index, first_allowed)
    if len(rebalances) < 24:
        raise BacktestError(
            f"only {len(rebalances)} monthly rebalances available; need at least 24 for a meaningful test"
        )
    cost_rate = request.cost_bps / 10_000.0
    tickers = list(frame.columns)

    def platform(as_of: pd.Timestamp) -> dict[str, float]:
        return point_in_time_weights(prices, as_of, lookback_days, request.risk_lambda, "equilibrium")

    def historical(as_of: pd.Timestamp) -> dict[str, float]:
        return point_in_time_weights(prices, as_of, lookback_days, request.risk_lambda, "historical")

    def windowed(mode: str):
        return lambda as_of: point_in_time_weights(prices, as_of, lookback_days, request.risk_lambda, mode)

    equal = {t: 1.0 / len(tickers) for t in tickers}
    bench = {t: (1.0 if t == BENCHMARK_TICKER else 0.0) for t in tickers}
    sixty_forty = sixty_forty_weights(tickers)

    defs = [
        ("platform", "QuantAI allocation", "Black-Litterman equilibrium prior + your risk level, rebuilt monthly", platform, True, False),
        ("historical", "Historical-mean Markowitz", "Mean-variance on the trailing average return (the Phase 3 optimizer)", historical, False, False),
        ("min_cvar", "Minimum CVaR", "The platform's CVaR optimizer: lowest 95% expected shortfall of daily returns, 25% cap", windowed("min_cvar"), False, False),
        ("min_variance", "Minimum variance", "Lowest-variance mix under the same 25% cap; uses no return estimates", windowed("min_variance"), False, False),
        ("risk_parity", "Risk parity", "Every asset contributes equal risk (uncapped); uses no return estimates", windowed("risk_parity"), False, False),
        ("sixty_forty", "60/40", "60% equities and 40% Treasuries, equal within each group, rebalanced monthly (gold excluded)", lambda _d: sixty_forty, False, False),
        ("equal", "Equal weight", f"1/{len(tickers)} in every asset, rebalanced monthly", lambda _d: equal, False, False),
        ("benchmark", "S&P BSE Sensex (price index)", "Naive benchmark: bought once, never rebalanced", lambda _d: bench, False, True),
    ]
    runs: dict[str, StrategyRun] = {}
    for sid, name, _desc, fn, _rec, _bm in defs:
        runs[sid] = run_strategy(name, frame, fn, rebalances, cost_rate)
        logger.info("backtest %s done: %d days", sid, len(runs[sid].daily_returns))

    strategies = [
        StrategyResult(
            id=sid,
            name=name,
            description=desc,
            is_recommended=rec,
            is_benchmark=bm,
            metrics=_metrics(runs[sid], request.risk_free_rate),
            yearly_returns=calendar_year_returns(runs[sid].daily_returns),
            curve=_curve(runs[sid]),
        )
        for sid, name, desc, _fn, rec, bm in defs
    ]

    comparisons = []
    for sid, name, *_ in defs[1:]:
        comp = _comparison(runs["platform"], runs[sid], name, request.risk_free_rate)
        comp.versus_id = sid
        comparisons.append(comp)

    versus_equal = []
    for sid, name, *_ in defs:
        if sid == "equal":
            continue
        comp = _comparison(runs[sid], runs["equal"], "Equal weight", request.risk_free_rate, name)
        comp.strategy_id, comp.strategy_name, comp.versus_id = sid, name, "equal"
        versus_equal.append(comp)

    returns = runs["platform"].daily_returns
    return BacktestResponse(
        start_date=returns.index[0].date(),
        end_date=returns.index[-1].date(),
        n_rebalances=len(rebalances),
        n_days=len(returns),
        risk_lambda=request.risk_lambda,
        lookback_years=request.lookback_years,
        cost_bps=request.cost_bps,
        risk_free_rate=request.risk_free_rate,
        tickers=tickers,
        strategies=strategies,
        comparisons=comparisons,
        versus_equal_weight=versus_equal,
        notes=_repair_notes(repairs) + NOTES,
    )
