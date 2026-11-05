"""Panel assembly, leakage-safe chronological splitting, and feature scaling.

Pure code: callers supply price frames; nothing here touches Mongo.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import pandas as pd

from .constants import (
    EMBARGO_DAYS,
    MIN_TEST_DATES,
    SCALER_CLIP,
    TRAIN_FRACTION,
    VAL_FRACTION,
)
from .features import (
    FEATURE_COLUMNS,
    FeatureError,
    build_features,
    build_targets,
)


class DatasetError(ValueError):
    """Raised when a panel or split cannot be built safely."""


@dataclass(frozen=True)
class PanelResult:
    panel: pd.DataFrame
    excluded: dict[str, str]


@dataclass(frozen=True)
class Splits:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame

    def summary(self) -> dict[str, dict[str, object]]:
        out: dict[str, dict[str, object]] = {}
        for name, frame in (("train", self.train), ("val", self.val), ("test", self.test)):
            out[name] = {
                "rows": int(len(frame)),
                "dates": int(frame.index.nunique()),
                "start": frame.index.min().date().isoformat(),
                "end": frame.index.max().date().isoformat(),
            }
        return out


@dataclass(frozen=True)
class FeatureScaler:
    """Z-score scaler fitted on training rows only; JSON-serializable."""

    mean: dict[str, float]
    std: dict[str, float]

    @classmethod
    def fit(
        cls, frame: pd.DataFrame, columns: tuple[str, ...] = FEATURE_COLUMNS
    ) -> "FeatureScaler":
        cols = list(columns)
        mean = frame[cols].mean()
        std = frame[cols].std(ddof=0)
        if std.isna().any() or (std <= 0).any():
            bad = std[(std.isna()) | (std <= 0)].index.tolist()
            raise DatasetError(f"zero or undefined variance in training features: {bad}")
        return cls(mean=mean.to_dict(), std=std.to_dict())

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        cols = list(self.mean)
        mean = pd.Series(self.mean)[cols]
        std = pd.Series(self.std)[cols]
        z = (frame[cols] - mean) / std
        return z.clip(-SCALER_CLIP, SCALER_CLIP)

    def to_dict(self) -> dict[str, dict[str, float]]:
        return {"mean": dict(self.mean), "std": dict(self.std)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Mapping[str, float]]) -> "FeatureScaler":
        return cls(mean=dict(data["mean"]), std=dict(data["std"]))


def build_ticker_frame(ticker: str, prices: pd.DataFrame) -> pd.DataFrame:
    """Features joined with targets for one ticker; incomplete rows dropped."""
    features = build_features(prices)
    targets = build_targets(prices)
    frame = features.join(targets, how="inner").dropna()
    frame["trend_up"] = (frame["fwd_return"] > 0).astype(int)
    frame["ticker"] = ticker
    return frame


def build_panel(prices_by_ticker: Mapping[str, pd.DataFrame]) -> PanelResult:
    """Stack all tickers into one date-indexed panel.

    A ticker that cannot produce a usable frame is excluded and reported,
    never imputed.
    """
    frames: list[pd.DataFrame] = []
    excluded: dict[str, str] = {}
    for ticker, prices in prices_by_ticker.items():
        try:
            frames.append(build_ticker_frame(ticker, prices))
        except FeatureError as exc:
            excluded[ticker] = str(exc)

    if not frames:
        raise DatasetError(f"no ticker produced a usable frame: {excluded}")

    panel = pd.concat(frames)
    panel = panel.sort_values("ticker", kind="stable").sort_index(kind="stable")
    panel.index.name = "date"
    return PanelResult(panel=panel, excluded=excluded)


def split_panel(
    panel: pd.DataFrame,
    train_fraction: float = TRAIN_FRACTION,
    val_fraction: float = VAL_FRACTION,
    embargo: int = EMBARGO_DAYS,
) -> Splits:
    """Chronological train/val/test split by date with an embargo gap.

    The gap (in union-dates) between splits is at least the target horizon, so
    no training row's forward window reaches into validation, and none from
    validation reaches into test. Splitting by date keeps all tickers on the
    same side of every boundary.
    """
    if not (0 < train_fraction < 1 and 0 < val_fraction < 1):
        raise DatasetError("fractions must be in (0, 1)")
    if train_fraction + val_fraction >= 1:
        raise DatasetError("train + val fractions must leave room for test")
    if embargo < 0:
        raise DatasetError("embargo must be non-negative")

    dates = panel.index.unique().sort_values()
    n = len(dates)
    n_train = int(n * train_fraction)
    n_val = int(n * val_fraction)
    val_start = n_train + embargo
    val_end = val_start + n_val
    test_start = val_end + embargo

    if n_train < 1 or n_val < 1 or test_start >= n or (n - test_start) < MIN_TEST_DATES:
        raise DatasetError(
            f"insufficient history for split: {n} dates, "
            f"test would have {max(n - test_start, 0)} (min {MIN_TEST_DATES})"
        )

    idx = panel.index
    train = panel[idx <= dates[n_train - 1]]
    val = panel[(idx >= dates[val_start]) & (idx <= dates[val_end - 1])]
    test = panel[idx >= dates[test_start]]
    return Splits(train=train, val=val, test=test)