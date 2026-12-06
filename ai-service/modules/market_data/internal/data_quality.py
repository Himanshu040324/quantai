"""
Bad-tick repair for adjusted-close series. Pure pandas, no I/O.

Yahoo occasionally serves a corrupt price for a day or two that then snaps back (observed:
NIFTYBEES.NS on 2019-12-19 at -90%, restored on 2019-12-23). Left in, such a spike produces a
fake 239% volatility and poisons every rolling covariance window that contains it.

A day is treated as a bad tick only if ALL of these hold, so genuine crashes are kept:
  1. its one-day move is at least MIN_JUMP and at least JUMP_SIGMAS trailing standard deviations;
  2. within MAX_REVERSAL_DAYS sessions the price returns to within REVERSAL_TOLERANCE of the
     pre-move level (a real crash does not fully undo itself in days).
The flagged prices are removed (the previous price is carried), and every repair is reported.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

MIN_JUMP = 0.10
JUMP_SIGMAS = 6.0
TRAILING_DAYS = 60
MAX_REVERSAL_DAYS = 5
REVERSAL_TOLERANCE = 0.03


@dataclass(frozen=True)
class PriceRepair:
    ticker: str
    first_date: pd.Timestamp
    last_date: pd.Timestamp
    n_days: int


def repair_price_spikes(ticker: str, prices: pd.Series) -> tuple[pd.Series, list[PriceRepair]]:
    """Return (repaired series, repairs). Bad days are dropped from the series."""
    series = prices.dropna().sort_index()
    values = series.to_numpy(dtype=float)
    n = len(values)
    if n < TRAILING_DAYS + MAX_REVERSAL_DAYS:
        return series, []

    simple = np.concatenate([[np.nan], values[1:] / values[:-1] - 1.0])
    trailing_sd = pd.Series(simple).rolling(TRAILING_DAYS, min_periods=20).std().shift(1).to_numpy()
    bad = np.zeros(n, dtype=bool)
    repairs: list[PriceRepair] = []

    t = 1
    while t < n:
        move = abs(simple[t])
        sd = trailing_sd[t]
        big = move >= MIN_JUMP and (np.isnan(sd) or move >= JUMP_SIGMAS * sd)
        if big:
            base = values[t - 1]
            for k in range(1, MAX_REVERSAL_DAYS + 1):
                if t + k >= n:
                    break
                if abs(values[t + k] / base - 1.0) <= REVERSAL_TOLERANCE:
                    bad[t : t + k] = True
                    repairs.append(PriceRepair(ticker, series.index[t], series.index[t + k - 1], k))
                    t += k
                    break
        t += 1

    return series[~bad], repairs


def describe_repairs(repairs: list[PriceRepair]) -> str:
    """Human-readable spans, e.g. 'NIFTYBEES.NS 2019-12-19 to 2019-12-20; ...'."""
    return "; ".join(
        f"{r.ticker} {r.first_date.date()}" + (f" to {r.last_date.date()}" if r.n_days > 1 else "")
        for r in repairs
    )
