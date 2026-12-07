"""
Orchestration for POST /simulate: assumptions (from optimization's public contract) ->
Monte Carlo -> historical stress replays (prices via market_data's public contract).

Nothing here is learned or generated: the return assumptions are the Black-Litterman
posterior, risk is the sample covariance, and the stress tests replay real past prices.
"""
import logging

import numpy as np
import pandas as pd
from motor.motor_asyncio import AsyncIOMotorDatabase

from modules.market_data import get_ohlcv_range_inr
from modules.optimization import get_return_assumptions
from modules.simulation.internal.constants import (
    BAND_PERCENTILES,
    MONTHS_PER_YEAR,
    STRESS_PROXIES,
    STRESS_SCENARIOS,
    StressScenario,
)
from modules.simulation.internal.money import array_to_minor_units, to_minor_units
from modules.simulation.internal.monte_carlo import (
    SimulationError,
    probability_at_least,
    probability_below,
    simulate_wealth,
)
from modules.simulation.internal.schemas import (
    AssetAssumption,
    AssetStressImpact,
    SimulationAssumptions,
    SimulationRequest,
    SimulationResponse,
    StressResult,
    TerminalSummary,
    WealthBand,
)
from modules.simulation.internal.stress import covers_window, replay_scenario

logger = logging.getLogger("quantai.simulation.service")

ASSUMPTION_NOTES = [
    "Returns are modelled as jointly normal each month, preserving the historical correlations "
    "between assets. Real markets have fatter tails, so extreme outcomes are understated.",
    "Expected returns are the Black-Litterman posterior. The ML forecasters showed no skill "
    "over a plain historical mean, so with no sentiment views these equal the equilibrium "
    "prior: treat the probabilities as scenario statements, not predictions.",
    "The portfolio is rebalanced to the allocation every month; contributions arrive at each "
    "month end. No fees, taxes, inflation adjustment or currency conversion are modelled "
    "(INR and USD assets are treated in one common unit).",
    "'Probability of loss' is the chance that final wealth is below the total amount invested "
    "(initial amount plus all contributions).",
    "Stress tests replay real price moves buy-and-hold from the start of each window, applied "
    "to today's initial amount and allocation. They show what a past crisis would have done, "
    "not what the next one will do.",
]


async def _price_series(db: AsyncIOMotorDatabase, ticker: str, scenario: StressScenario) -> pd.Series:
    response = await get_ohlcv_range_inr(db, ticker, scenario.start, scenario.end)
    return pd.Series(
        [bar.adj_close for bar in response.bars],
        index=pd.DatetimeIndex([bar.date for bar in response.bars]),
    )


async def _load_prices(
    db: AsyncIOMotorDatabase, tickers: list[str], scenario: StressScenario
) -> tuple[dict[str, pd.Series], dict[str, str]]:
    """Prices per ticker for the scenario window. An asset whose own history does not reach
    the window is replaced by its configured proxy (if any); substitutions are returned."""
    prices: dict[str, pd.Series] = {}
    proxies: dict[str, str] = {}
    for ticker in tickers:
        series = await _price_series(db, ticker, scenario)
        proxy = STRESS_PROXIES.get(ticker)
        if proxy and not covers_window(series, scenario.start, scenario.end):
            series = await _price_series(db, proxy, scenario)
            proxies[ticker] = proxy
        prices[ticker] = series
    return prices, proxies


async def _run_stress_test(
    db: AsyncIOMotorDatabase,
    scenario: StressScenario,
    weights: dict[str, float],
    initial_amount: int,
) -> StressResult:
    base = {"id": scenario.id, "name": scenario.name, "description": scenario.description}
    held = [t for t, w in weights.items() if w > 0]
    try:
        prices, proxies = await _load_prices(db, held, scenario)
        outcome = replay_scenario(prices, weights, scenario.start, scenario.end)
    except Exception as exc:  # noqa: BLE001 - a failed fetch or missing history must not sink the simulation
        logger.warning("stress scenario %s unavailable: %s", scenario.id, exc)
        return StressResult(**base, status="unavailable", reason=str(exc))

    value_after = to_minor_units(initial_amount * (1.0 + outcome.portfolio_return))
    return StressResult(
        **base,
        status="ok",
        start_date=outcome.start_date,
        end_date=outcome.end_date,
        portfolio_return=outcome.portfolio_return,
        max_drawdown=outcome.max_drawdown,
        value_before=initial_amount,
        value_after=value_after,
        change=value_after - initial_amount,
        assets=[
            AssetStressImpact(
                ticker=t,
                weight=weights[t],
                asset_return=outcome.asset_returns[t],
                contribution=outcome.contributions[t],
                proxy_used=proxies.get(t),
            )
            for t in held
        ],
    )


async def simulate_portfolio(
    db: AsyncIOMotorDatabase, request: SimulationRequest
) -> SimulationResponse:
    assumptions = await get_return_assumptions(db, request.years)

    requested = {a.ticker: a.weight for a in request.allocations}
    unknown = sorted(set(requested) - set(assumptions.tickers))
    if unknown:
        raise SimulationError(f"tickers not available for simulation: {', '.join(unknown)}")

    weights = np.array([requested.get(t, 0.0) for t in assumptions.tickers])
    weights = weights / weights.sum()  # absorb the optimizer's 6-dp rounding
    horizon_months = request.horizon_years * MONTHS_PER_YEAR

    result = simulate_wealth(
        weights=weights,
        expected_returns=assumptions.expected_returns,
        covariance=assumptions.covariance,
        initial_amount=request.initial_amount,
        monthly_contribution=request.monthly_contribution,
        horizon_months=horizon_months,
        n_paths=request.n_paths,
        seed=request.seed,
    )

    bands = [
        WealthBand(
            month=month,
            **{f"p{p}": int(value) for p, value in zip(BAND_PERCENTILES, row)},
        )
        for month, row in enumerate(result.bands)
    ]
    terminal_pcts = np.percentile(result.terminal, BAND_PERCENTILES)
    terminal = TerminalSummary(
        mean=to_minor_units(float(result.terminal.mean())),
        **{f"p{p}": to_minor_units(float(v)) for p, v in zip(BAND_PERCENTILES, terminal_pcts)},
    )

    weight_by_ticker = dict(zip(assumptions.tickers, weights.tolist()))
    vols = np.sqrt(np.diag(assumptions.covariance))
    held = [i for i, t in enumerate(assumptions.tickers) if weights[i] > 0]
    sim_assumptions = SimulationAssumptions(
        n_views=assumptions.n_views,
        portfolio_expected_return=float(weights @ assumptions.expected_returns),
        portfolio_volatility=float(np.sqrt(weights @ assumptions.covariance @ weights)),
        assets=[
            AssetAssumption(
                ticker=assumptions.tickers[i],
                weight=float(weights[i]),
                expected_return=float(assumptions.expected_returns[i]),
                volatility=float(vols[i]),
            )
            for i in held
        ],
    )

    stress_tests = [
        await _run_stress_test(db, scenario, weight_by_ticker, request.initial_amount)
        for scenario in (STRESS_SCENARIOS if request.include_stress else ())
    ]

    notes = list(ASSUMPTION_NOTES) + assumptions.notes
    if assumptions.excluded_tickers:
        notes.append(f"Excluded for lack of price data: {', '.join(assumptions.excluded_tickers)}.")

    return SimulationResponse(
        horizon_months=horizon_months,
        n_paths=request.n_paths,
        seed=request.seed,
        initial_amount=request.initial_amount,
        monthly_contribution=request.monthly_contribution,
        total_contributed=result.total_contributed,
        target_amount=request.target_amount,
        probability_of_target=(
            probability_at_least(result.terminal, request.target_amount)
            if request.target_amount is not None
            else None
        ),
        probability_of_loss=probability_below(result.terminal, result.total_contributed),
        terminal=terminal,
        bands=bands,
        assumptions=sim_assumptions,
        stress_tests=stress_tests,
        notes=notes,
    )
