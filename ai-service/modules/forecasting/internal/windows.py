"""Pure construction of (lookback x features) windows from the exported dataset.

A window ends on the sample's own date and uses only that ticker's own
preceding rows, so it never mixes tickers. Windows may reach back across split
boundaries (features are past data); the sample's split is decided solely by
its end date, and embargo-dated samples are never emitted.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from modules.forecasting.internal.bundle import (
    SPLIT_COLUMN,
    SPLIT_TEST,
    SPLIT_TRAIN,
    SPLIT_VAL,
)
from modules.forecasting.internal.constants import LOOKBACK_DAYS, VOL_WINDOW
from modules.forecasting.internal.dataset import DatasetError, FeatureScaler
from modules.forecasting.internal.training_config import MAX_CALENDAR_GAP_DAYS

TARGET_ORDER = ("fwd_return", "fwd_vol")
SAMPLE_SPLITS = (SPLIT_TRAIN, SPLIT_VAL, SPLIT_TEST)
MOMENTUM_COLUMN = "ret_20d"
VOL_COLUMN = f"vol_{VOL_WINDOW}d"


@dataclass(frozen=True, eq=False)
class WindowedSplit:
    """x: (n, lookback, n_features) scaled; y: (n, 2) [fwd_return, fwd_vol] raw.

    meta has columns date, ticker, ret_20d, vol_20d (unscaled values at the
    sample date, used by the persistence baselines).
    """

    x: np.ndarray
    y: np.ndarray
    trend_up: np.ndarray
    meta: pd.DataFrame

    def __len__(self) -> int:
        return int(self.x.shape[0])


@dataclass(frozen=True, eq=False)
class WindowedData:
    splits: dict[str, WindowedSplit]
    skipped_gap_windows: int
    feature_columns: tuple[str, ...]


def build_windows(
    dataset: pd.DataFrame,
    scaler: FeatureScaler,
    lookback: int = LOOKBACK_DAYS,
    max_gap_days: int = MAX_CALENDAR_GAP_DAYS,
) -> WindowedData:
    if lookback < 2:
        raise DatasetError("lookback must be at least 2")

    feature_cols = list(scaler.mean)
    required = {*feature_cols, *TARGET_ORDER, "trend_up", "ticker", SPLIT_COLUMN}
    required |= {MOMENTUM_COLUMN, VOL_COLUMN}
    missing = required - set(dataset.columns)
    if missing:
        raise DatasetError(f"dataset is missing columns: {sorted(missing)}")

    scaled = scaler.transform(dataset).to_numpy(dtype=np.float32)
    targets = dataset[list(TARGET_ORDER)].to_numpy(dtype=float)
    trend = dataset["trend_up"].to_numpy(dtype=int)
    raw_momentum = dataset[MOMENTUM_COLUMN].to_numpy(dtype=float)
    raw_vol = dataset[VOL_COLUMN].to_numpy(dtype=float)
    tickers = dataset["ticker"].to_numpy()
    labels = dataset[SPLIT_COLUMN].to_numpy()
    index = dataset.index

    acc: dict[str, dict[str, list]] = {
        s: {"x": [], "y": [], "up": [], "date": [], "ticker": [], "mom": [], "vol": []}
        for s in SAMPLE_SPLITS
    }
    skipped = 0

    for ticker in pd.unique(tickers):
        rows = np.flatnonzero(tickers == ticker)
        rows = rows[np.argsort(index[rows].values, kind="stable")]
        dates = index[rows].values.astype("datetime64[D]")
        gap_days = np.diff(dates).astype(int)
        # bad[k] = number of oversized gaps among gap_days[0:k]
        bad = np.concatenate([[0], np.cumsum(gap_days > max_gap_days)])

        for pos in range(lookback - 1, len(rows)):
            label = labels[rows[pos]]
            if label not in acc:
                continue
            if bad[pos] - bad[pos - lookback + 1] != 0:
                skipped += 1
                continue
            window_rows = rows[pos - lookback + 1 : pos + 1]
            bucket = acc[label]
            bucket["x"].append(scaled[window_rows])
            bucket["y"].append(targets[rows[pos]])
            bucket["up"].append(trend[rows[pos]])
            bucket["date"].append(index[rows[pos]])
            bucket["ticker"].append(ticker)
            bucket["mom"].append(raw_momentum[rows[pos]])
            bucket["vol"].append(raw_vol[rows[pos]])

    splits: dict[str, WindowedSplit] = {}
    for name, bucket in acc.items():
        if not bucket["x"]:
            raise DatasetError(f"no usable windows in split '{name}'")
        splits[name] = WindowedSplit(
            x=np.stack(bucket["x"]).astype(np.float32),
            y=np.asarray(bucket["y"], dtype=float),
            trend_up=np.asarray(bucket["up"], dtype=int),
            meta=pd.DataFrame(
                {
                    "date": pd.to_datetime(bucket["date"]),
                    "ticker": bucket["ticker"],
                    MOMENTUM_COLUMN: bucket["mom"],
                    VOL_COLUMN: bucket["vol"],
                }
            ),
        )

    return WindowedData(
        splits=splits,
        skipped_gap_windows=skipped,
        feature_columns=tuple(feature_cols),
    )