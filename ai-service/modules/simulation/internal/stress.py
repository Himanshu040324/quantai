"""
Historical stress replay - pure pandas/NumPy, no I/O.

Replays the actual price moves of a past crisis against the user's allocation: buy-and-hold
from the window start with the given weights (no rebalancing, no forecasting). A scenario is
reported as unavailable, never approximated, if any held asset lacks data for the window.
"""
from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd

from modules.simulation.internal.constants import STRESS_EDGE_TOLERANCE_DAYS


class ScenarioDataError(Exception):
    """A held asset has no usable price history for the scenario window."""


@dataclass(frozen=True)
class ScenarioOutcome:
    start_date: date
    end_date: date
    portfolio_return: float  # fraction, e.g. -0.34
    max_drawdown: float  # most negative peak-to-trough along the path (<= 0)
    asset_returns: dict[str, float]
    contributions: dict[str, float]  # weight * asset return; sums to portfolio_return


def covers_window(series: pd.Series | None, start: date, end: date) -> bool:
    """True if the series has prices near both edges of [start, end]."""
    if series is None or series.empty:
        return False
    window = series.sort_index().loc[pd.Timestamp(start):pd.Timestamp(end)].dropna()
    tolerance = timedelta(days=STRESS_EDGE_TOLERANCE_DAYS)
    return (
        not window.empty
        and window.index[0].date() <= start + tolerance
        and window.index[-1].date() >= end - tolerance
    )


def replay_scenario(
    prices: dict[str, pd.Series], weights: dict[str, float], start: date, end: date
) -> ScenarioOutcome:
    held = {t: w for t, w in weights.items() if w > 0}
    if not held:
        raise ScenarioDataError("allocation holds no assets")

    columns: dict[str, pd.Series] = {}
    for ticker in held:
        series = prices.get(ticker)
        if not covers_window(series, start, end):
            raise ScenarioDataError(f"{ticker} has no price history covering {start} to {end}")
        columns[ticker] = series.sort_index().loc[pd.Timestamp(start):pd.Timestamp(end)].dropna()

    # Exchanges close on different days: carry the last price forward, then keep only the
    # dates from which every asset has a price.
    frame = pd.DataFrame(columns).sort_index().ffill().dropna()
    if len(frame) < 2:
        raise ScenarioDataError("fewer than two common price dates in the window")

    relative = frame / frame.iloc[0]
    weight_vector = pd.Series(held)
    path = relative.mul(weight_vector, axis=1).sum(axis=1) / weight_vector.sum()
    asset_returns = (relative.iloc[-1] - 1.0).to_dict()
    contributions = {t: held[t] / weight_vector.sum() * asset_returns[t] for t in held}
    drawdown = path / path.cummax() - 1.0

    return ScenarioOutcome(
        start_date=frame.index[0].date(),
        end_date=frame.index[-1].date(),
        portfolio_return=float(path.iloc[-1] - 1.0),
        max_drawdown=float(drawdown.min()),
        asset_returns={t: float(v) for t, v in asset_returns.items()},
        contributions={t: float(v) for t, v in contributions.items()},
    )
