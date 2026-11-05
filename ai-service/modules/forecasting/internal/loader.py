"""Pure conversion of cached OHLCV bars into the price frame that
features.py expects.

Reads bars by attribute (duck typing) so this module never imports
market_data's internal schemas, keeping the public-contract boundary intact.
"""

from __future__ import annotations

import datetime as dt
from typing import Protocol, Sequence

import pandas as pd

PRICE_FRAME_COLUMNS = ("adj_close", "high", "low", "volume")


class BarLike(Protocol):
    date: dt.date
    high: float
    low: float
    adj_close: float
    volume: int


def bars_to_price_frame(bars: Sequence[BarLike]) -> pd.DataFrame:
    """Date-indexed, ascending frame with adj_close/high/low/volume.

    Empty input yields an empty frame with the right columns, which
    build_features then rejects with a FeatureError (and the ticker is
    reported as excluded rather than silently dropped).
    """
    if not bars:
        return pd.DataFrame(
            columns=list(PRICE_FRAME_COLUMNS),
            index=pd.DatetimeIndex([]),
            dtype=float,
        )

    frame = pd.DataFrame(
        {
            "adj_close": [bar.adj_close for bar in bars],
            "high": [bar.high for bar in bars],
            "low": [bar.low for bar in bars],
            "volume": [float(bar.volume) for bar in bars],
        },
        index=pd.DatetimeIndex([bar.date for bar in bars]),
    )
    return frame.sort_index()