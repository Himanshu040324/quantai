"""
Walk-forward engine: pure NumPy/pandas, no I/O.

At each rebalance date the strategy sees only prices dated on or before that date and chooses
target weights. Those weights earn the NEXT day's return onwards (decide at the close, earn
from the following session), drifting with prices until the next rebalance. Transaction cost
is charged on turnover = sum |target - drifted weight| at each rebalance, including the
initial purchase. There is no look-ahead and no in-sample fitting of the test period.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

WeightFn = Callable[[pd.Timestamp], dict[str, float]]


class BacktestError(Exception):
    """Raised when the backtest cannot be run honestly (missing history, bad weights)."""


@dataclass
class StrategyRun:
    name: str
    daily_returns: pd.Series
    turnovers: list[float] = field(default_factory=list)
    cost_drag: float = 0.0  # sum of per-rebalance cost fractions
    final_weights: dict[str, float] = field(default_factory=dict)


def month_end_dates(index: pd.DatetimeIndex, first_allowed: pd.Timestamp) -> list[pd.Timestamp]:
    """Last trading day of each calendar month on or after `first_allowed`, excluding the
    final data day (nothing would be earned after it)."""
    eligible = index[index >= first_allowed]
    last_per_month = pd.Series(eligible, index=eligible).groupby([eligible.year, eligible.month]).last()
    dates = [pd.Timestamp(d) for d in last_per_month.to_numpy()]
    return [d for d in dates if d < index[-1]]


def run_strategy(
    name: str,
    prices: pd.DataFrame,
    weight_fn: WeightFn,
    rebalance_dates: list[pd.Timestamp],
    cost_rate: float,
) -> StrategyRun:
    """Simulate one strategy over `prices` (union calendar, no NaN) from the first rebalance."""
    if not rebalance_dates:
        raise BacktestError("no rebalance dates")
    if not 0.0 <= cost_rate < 0.1:
        raise BacktestError("cost_rate must be a fraction in [0, 0.1)")
    tickers = list(prices.columns)
    simple = prices.pct_change()
    if simple.iloc[1:].isna().any().any():
        raise BacktestError("price frame contains gaps")

    drifted = np.zeros(len(tickers))
    pieces: list[pd.Series] = []
    turnovers: list[float] = []
    cost_drag = 0.0
    boundaries = rebalance_dates + [prices.index[-1]]

    for start, end in zip(boundaries[:-1], boundaries[1:]):
        raw = weight_fn(start)
        unknown = set(raw) - set(tickers)
        if unknown:
            raise BacktestError(f"{name}: weights for unknown tickers {sorted(unknown)}")
        target = np.array([raw.get(t, 0.0) for t in tickers], dtype=float)
        if (target < -1e-9).any() or abs(target.sum() - 1.0) > 1e-4:
            raise BacktestError(f"{name}: invalid weights at {start.date()} (sum={target.sum():.6f})")
        target = np.clip(target, 0.0, None)
        target = target / target.sum()

        turnover = float(np.abs(target - drifted).sum())
        turnovers.append(turnover)
        cost = cost_rate * turnover
        cost_drag += cost

        period = simple.loc[(simple.index > start) & (simple.index <= end)].to_numpy()
        growth = np.cumprod(1.0 + period, axis=0)
        value = growth @ target  # buy-and-hold value of 1 invested at `start`
        previous = np.concatenate([[1.0], value[:-1]])
        daily = value / previous - 1.0
        daily[0] = (1.0 - cost) * (1.0 + daily[0]) - 1.0
        pieces.append(pd.Series(daily, index=simple.index[(simple.index > start) & (simple.index <= end)]))

        drifted = target * growth[-1] / value[-1]

    returns = pd.concat(pieces)
    return StrategyRun(
        name=name,
        daily_returns=returns,
        turnovers=turnovers,
        cost_drag=cost_drag,
        final_weights={t: float(w) for t, w in zip(tickers, drifted)},
    )
