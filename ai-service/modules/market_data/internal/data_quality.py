"""
Bad-tick repair for adjusted-close series. Pure pandas, no I/O.

Yahoo occasionally serves a corrupt price for a day or two that then snaps back (observed:
NIFTYBEES.NS on 2019-12-19 at -90%, restored on 2019-12-23), and some corporate actions (bonus
issues, splits) leave a one-day artifact in the adjusted close. Left in, such a spike produces a
fake 239% volatility and poisons every rolling covariance window that contains it.

A day is treated as a bad tick only if ALL of these hold, so genuine crashes are kept:
  1. its one-day move is at least MIN_JUMP and at least JUMP_SIGMAS trailing standard deviations;
  2. within MAX_REVERSAL_DAYS sessions the price returns to within REVERSAL_TOLERANCE of the
     pre-move level (a real crash does not fully undo itself in days);
  3. (when the other assets are supplied) the move is NOT corroborated by them. A corrupt tick is
     idiosyncratic; a real market-wide move (the 2008 rally, the March 2020 crash) shows up in
     many assets within a day of each other, in particular in a violent whipsaw that also reverses.
     "Corroborated" means: at least half of the other assets had a same-direction day of at least
     CONFIRM_PEER_MOVE within CONFIRM_WINDOW_DAYS calendar days of the spike.

Why rule 3 exists: without it the repair deleted the 2008-10-13 rally (SPY +14.5%) and the
2020-03-23 crash (ICICI Bank -17.8%, L&T -16.3%), understating risk in exactly the crises that
matter. On the 16-asset universe the three real data errors (bonus-issue/split artifacts of 2005
and 2006) had a median peer move of +0.1% to +1.2%; the three real crisis days had +7.1% to +7.6%.
The 3% threshold sits well inside that gap and is about three daily standard deviations of a
broad market.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd

MIN_JUMP = 0.10
JUMP_SIGMAS = 6.0
TRAILING_DAYS = 60
MAX_REVERSAL_DAYS = 5
REVERSAL_TOLERANCE = 0.03

CONFIRM_PEER_MOVE = 0.03
CONFIRM_WINDOW_DAYS = 1
MIN_PEERS_FOR_CONFIRMATION = 3


@dataclass(frozen=True)
class PriceRepair:
    ticker: str
    first_date: pd.Timestamp
    last_date: pd.Timestamp
    n_days: int


@dataclass(frozen=True)
class KeptSpike:
    """A spike that looked like a bad tick but was kept because other assets moved with it."""

    ticker: str
    date: pd.Timestamp
    move: float
    peer_median_move: float


def _peer_support(
    ticker: str,
    date: pd.Timestamp,
    sign: float,
    peer_returns: Mapping[str, pd.Series],
) -> float | None:
    """Median over the other assets of their most extreme same-direction daily move within
    CONFIRM_WINDOW_DAYS of `date`. None when too few peers have data to judge."""
    lo = date - pd.Timedelta(days=CONFIRM_WINDOW_DAYS)
    hi = date + pd.Timedelta(days=CONFIRM_WINDOW_DAYS)
    best: list[float] = []
    for name, returns in peer_returns.items():
        if name == ticker:
            continue
        window = returns.loc[lo:hi].dropna()
        if len(window):
            best.append(float((window * sign).max()))
    if len(best) < MIN_PEERS_FOR_CONFIRMATION:
        return None
    return float(np.median(best))


def _repair(
    ticker: str,
    prices: pd.Series,
    peer_returns: Mapping[str, pd.Series] | None,
) -> tuple[pd.Series, list[PriceRepair], list[KeptSpike]]:
    series = prices.dropna().sort_index()
    values = series.to_numpy(dtype=float)
    n = len(values)
    if n < TRAILING_DAYS + MAX_REVERSAL_DAYS:
        return series, [], []

    simple = np.concatenate([[np.nan], values[1:] / values[:-1] - 1.0])
    trailing_sd = pd.Series(simple).rolling(TRAILING_DAYS, min_periods=20).std().shift(1).to_numpy()
    bad = np.zeros(n, dtype=bool)
    repairs: list[PriceRepair] = []
    kept: list[KeptSpike] = []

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
                    if peer_returns is not None:
                        support = _peer_support(
                            ticker, series.index[t], float(np.sign(simple[t])), peer_returns
                        )
                        if support is not None and support >= CONFIRM_PEER_MOVE:
                            kept.append(KeptSpike(ticker, series.index[t], float(simple[t]), support))
                            break  # a real market-wide move that happens to reverse: keep it
                    bad[t : t + k] = True
                    repairs.append(PriceRepair(ticker, series.index[t], series.index[t + k - 1], k))
                    t += k
                    break
        t += 1

    return series[~bad], repairs, kept


def repair_price_spikes(
    ticker: str,
    prices: pd.Series,
    peer_prices: Mapping[str, pd.Series] | None = None,
) -> tuple[pd.Series, list[PriceRepair]]:
    """Return (repaired series, repairs). Bad days are dropped from the series.

    Pass `peer_prices` (the other assets' price series) to keep spikes that other assets
    corroborate; without it every spike that reverses is treated as a bad tick (rules 1-2 only).
    """
    peer_returns = (
        {name: s.dropna().sort_index().pct_change() for name, s in peer_prices.items()}
        if peer_prices is not None
        else None
    )
    series, repairs, _kept = _repair(ticker, prices, peer_returns)
    return series, repairs


def repair_universe_spikes(
    prices_by_ticker: Mapping[str, pd.Series],
) -> tuple[dict[str, pd.Series], list[PriceRepair], list[KeptSpike]]:
    """Repair every asset using all the others as the corroboration set.

    Returns (repaired series per ticker, repairs, spikes kept because the market moved with them).
    """
    peer_returns = {
        name: s.dropna().sort_index().pct_change() for name, s in prices_by_ticker.items()
    }
    fixed: dict[str, pd.Series] = {}
    repairs: list[PriceRepair] = []
    kept: list[KeptSpike] = []
    for ticker, prices in prices_by_ticker.items():
        series, found, spared = _repair(ticker, prices, peer_returns)
        fixed[ticker] = series
        repairs.extend(found)
        kept.extend(spared)
    return fixed, repairs, kept


def describe_repairs(repairs: list[PriceRepair]) -> str:
    """Human-readable spans, e.g. 'NIFTYBEES.NS 2019-12-19 to 2019-12-20; ...'."""
    return "; ".join(
        f"{r.ticker} {r.first_date.date()}" + (f" to {r.last_date.date()}" if r.n_days > 1 else "")
        for r in repairs
    )


def describe_kept(kept: list[KeptSpike]) -> str:
    """e.g. 'SPY 2008-10-13 (+14.5%, peers +7.6%)'."""
    return "; ".join(
        f"{k.ticker} {k.date.date()} ({k.move:+.1%}, peers {k.peer_median_move:+.1%})" for k in kept
    )
