"""Pure feature and target construction from a single ticker's price bars.

Contract: `prices` has a sorted, unique DatetimeIndex and the columns
`adj_close`, `high`, `low`, `volume`. No I/O happens here.

Every feature at date t uses only data at or before t. Targets at date t use
data strictly after t. Rows lacking a full window are dropped, never filled.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .constants import (
    HORIZON_DAYS,
    MACD_FAST,
    MACD_SIGNAL,
    MACD_SLOW,
    MIN_PRICE_BARS,
    RSI_PERIOD,
    SMA_WINDOWS,
    TRADING_DAYS_PER_YEAR,
    VOL_WINDOW,
    VOLUME_Z_WINDOW,
)

REQUIRED_COLUMNS = ("adj_close", "high", "low", "volume")

FEATURE_COLUMNS = (
    "ret_1d",
    "ret_5d",
    "ret_20d",
    f"rsi_{RSI_PERIOD}",
    "macd_norm",
    "macd_signal_norm",
    "macd_hist_norm",
    *(f"sma_ratio_{w}" for w in SMA_WINDOWS),
    f"vol_{VOL_WINDOW}d",
    f"volume_z_{VOLUME_Z_WINDOW}",
    "hl_range",
)

TARGET_COLUMNS = ("fwd_return", "fwd_vol")


class FeatureError(ValueError):
    """Raised when a price frame cannot be turned into features or targets."""


def _validate_prices(prices: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in prices.columns]
    if missing:
        raise FeatureError(f"missing required columns: {missing}")
    if not isinstance(prices.index, pd.DatetimeIndex):
        raise FeatureError("index must be a DatetimeIndex")
    if prices.index.has_duplicates:
        raise FeatureError("index contains duplicate dates")
    if not prices.index.is_monotonic_increasing:
        raise FeatureError("index must be sorted ascending")
    if len(prices) < MIN_PRICE_BARS:
        raise FeatureError(
            f"need at least {MIN_PRICE_BARS} bars, got {len(prices)}"
        )
    if (prices["adj_close"] <= 0).any() or (prices["low"] <= 0).any():
        raise FeatureError("adj_close and low must be strictly positive")


def _rsi(close: pd.Series, period: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss
    return 100.0 - 100.0 / (1.0 + rs)


def _macd(close: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series]:
    ema_fast = close.ewm(span=MACD_FAST, adjust=False, min_periods=MACD_SLOW).mean()
    ema_slow = close.ewm(span=MACD_SLOW, adjust=False, min_periods=MACD_SLOW).mean()
    line = ema_fast - ema_slow
    signal = line.ewm(span=MACD_SIGNAL, adjust=False, min_periods=MACD_SIGNAL).mean()
    return line, signal, line - signal


def build_features(prices: pd.DataFrame) -> pd.DataFrame:
    """Return the feature frame, warm-up rows dropped."""
    _validate_prices(prices)

    close = prices["adj_close"]
    log_close = np.log(close)
    log_ret = log_close.diff()
    volume = prices["volume"].astype(float)
    macd_line, macd_signal, macd_hist = _macd(close)

    feats = pd.DataFrame(index=prices.index)
    feats["ret_1d"] = log_ret
    feats["ret_5d"] = log_close.diff(5)
    feats["ret_20d"] = log_close.diff(20)
    feats[f"rsi_{RSI_PERIOD}"] = _rsi(close, RSI_PERIOD)
    feats["macd_norm"] = macd_line / close
    feats["macd_signal_norm"] = macd_signal / close
    feats["macd_hist_norm"] = macd_hist / close
    for window in SMA_WINDOWS:
        feats[f"sma_ratio_{window}"] = close / close.rolling(window).mean() - 1.0
    feats[f"vol_{VOL_WINDOW}d"] = log_ret.rolling(VOL_WINDOW).std() * np.sqrt(
        TRADING_DAYS_PER_YEAR
    )
    rolling_vol = volume.rolling(VOLUME_Z_WINDOW)
    feats[f"volume_z_{VOLUME_Z_WINDOW}"] = (volume - rolling_vol.mean()) / rolling_vol.std()
    feats["hl_range"] = prices["high"] / prices["low"] - 1.0

    feats = feats.replace([np.inf, -np.inf], np.nan).dropna()
    return feats[list(FEATURE_COLUMNS)]


def build_targets(prices: pd.DataFrame) -> pd.DataFrame:
    """Forward targets over HORIZON_DAYS; the final HORIZON_DAYS rows are NaN.

    fwd_return: log(close[t+H] / close[t]), a raw H-day log return.
    fwd_vol: annualized std of daily log returns over days t+1..t+H.
    """
    _validate_prices(prices)

    log_close = np.log(prices["adj_close"])
    log_ret = log_close.diff()

    fwd_return = log_close.shift(-HORIZON_DAYS) - log_close
    fwd_vol = log_ret.rolling(HORIZON_DAYS).std().shift(-HORIZON_DAYS) * np.sqrt(
        TRADING_DAYS_PER_YEAR
    )
    return pd.DataFrame({"fwd_return": fwd_return, "fwd_vol": fwd_vol})