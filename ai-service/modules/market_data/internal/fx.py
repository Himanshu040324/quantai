"""
USD -> INR conversion of price bars.

The platform serves an Indian investor and reports everything in rupees. A USD-listed asset
(SPY, GLD, ...) therefore earns its dollar return PLUS the move in USD/INR, and carries that
currency risk. Converting at the price level (price_inr = price_usd * usd_inr) makes the
log return exactly the sum of the two, so no later code needs to know about currency.

No look-ahead: each bar uses the latest rate dated on or before the bar's own date (a US
holiday that is an Indian trading day carries the previous rate forward, never a future one).
Bars dated before the first available rate are dropped rather than guessed.
"""
from __future__ import annotations

from bisect import bisect_right

from modules.market_data.internal.schemas import OHLCVBar

# Yahoo's symbol for USD/INR (rupees per dollar).
FX_TICKER = "INR=X"


def convert_bars_to_inr(bars: list[OHLCVBar], rates: list[OHLCVBar]) -> list[OHLCVBar]:
    """Return `bars` with price fields multiplied by the USD/INR rate in force that day.

    `rates` are USD/INR daily bars; their adj_close is the rate (FX has no dividends, so
    close == adj_close). Volume is left unchanged (it is a share count, not a price).
    """
    if not bars:
        return []
    ordered = sorted(
        (r for r in rates if r.adj_close and r.adj_close > 0), key=lambda r: r.date
    )
    dates = [r.date for r in ordered]
    values = [r.adj_close for r in ordered]

    out: list[OHLCVBar] = []
    for bar in bars:
        i = bisect_right(dates, bar.date) - 1
        if i < 0:
            continue  # no rate yet: drop, do not guess
        fx = values[i]
        out.append(
            OHLCVBar(
                date=bar.date,
                open=round(bar.open * fx, 4),
                high=round(bar.high * fx, 4),
                low=round(bar.low * fx, 4),
                close=round(bar.close * fx, 4),
                adj_close=round(bar.adj_close * fx, 4),
                volume=bar.volume,
            )
        )
    return out
