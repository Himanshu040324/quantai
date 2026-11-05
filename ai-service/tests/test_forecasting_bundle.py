from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from modules.forecasting.internal import service
from modules.forecasting.internal.bundle import (
    SPLIT_COLUMN,
    SPLIT_EMBARGO,
    SPLIT_TEST,
    SPLIT_TRAIN,
    SPLIT_VAL,
    assemble_training_bundle,
)
from modules.forecasting.internal.dataset import DatasetError
from modules.forecasting.internal.features import FEATURE_COLUMNS
from modules.forecasting.internal.loader import bars_to_price_frame


def _bars(n: int = 900, seed: int = 1) -> list[SimpleNamespace]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.012, n)))
    high = close * (1.0 + np.abs(rng.normal(0.0, 0.004, n)))
    low = close * (1.0 - np.abs(rng.normal(0.0, 0.004, n)))
    volume = rng.integers(1_000_000, 5_000_000, n)
    return [
        SimpleNamespace(
            date=d.date(), high=float(h), low=float(lo), adj_close=float(c), volume=int(v)
        )
        for d, h, lo, c, v in zip(dates, high, low, close, volume)
    ]


def test_bars_to_price_frame_shape_and_order():
    bars = _bars(300)
    frame = bars_to_price_frame(list(reversed(bars)))
    assert list(frame.columns) == ["adj_close", "high", "low", "volume"]
    assert frame.index.is_monotonic_increasing
    assert frame["volume"].dtype == float
    assert len(frame) == 300


def test_empty_bars_give_empty_frame():
    frame = bars_to_price_frame([])
    assert frame.empty
    assert isinstance(frame.index, pd.DatetimeIndex)


def test_bundle_labels_and_counts():
    frames = {
        "A": bars_to_price_frame(_bars(seed=1)),
        "B": bars_to_price_frame(_bars(seed=2)),
    }
    bundle = assemble_training_bundle(frames)
    data = bundle.dataset

    for col in (*FEATURE_COLUMNS, "fwd_return", "fwd_vol", "trend_up", "ticker", SPLIT_COLUMN):
        assert col in data.columns

    counts = data[SPLIT_COLUMN].value_counts()
    assert counts[SPLIT_TRAIN] == bundle.split_summary["train"]["rows"]
    assert counts[SPLIT_VAL] == bundle.split_summary["val"]["rows"]
    assert counts[SPLIT_TEST] == bundle.split_summary["test"]["rows"]
    assert counts[SPLIT_EMBARGO] > 0


def test_split_label_dates_do_not_overlap():
    frames = {"A": bars_to_price_frame(_bars(seed=1))}
    data = assemble_training_bundle(frames).dataset
    by = {s: data[data[SPLIT_COLUMN] == s].index for s in (SPLIT_TRAIN, SPLIT_VAL, SPLIT_TEST)}
    assert by[SPLIT_TRAIN].max() < by[SPLIT_VAL].min()
    assert by[SPLIT_VAL].max() < by[SPLIT_TEST].min()


def test_scaler_is_fitted_on_train_rows_only():
    frames = {"A": bars_to_price_frame(_bars(seed=1)), "B": bars_to_price_frame(_bars(seed=2))}
    bundle = assemble_training_bundle(frames)
    data = bundle.dataset
    train_mean = data[data[SPLIT_COLUMN] == SPLIT_TRAIN]["ret_20d"].mean()
    assert bundle.scaler.mean["ret_20d"] == pytest.approx(train_mean)
    assert bundle.scaler.mean["ret_20d"] != pytest.approx(data["ret_20d"].mean(), abs=1e-12)


def test_fetch_failures_and_short_tickers_are_reported():
    frames = {
        "GOOD": bars_to_price_frame(_bars(seed=1)),
        "SHORT": bars_to_price_frame(_bars(n=100, seed=3)),
    }
    bundle = assemble_training_bundle(frames, {"FAILED": "fetch failed: boom"})
    assert set(bundle.excluded) == {"FAILED", "SHORT"}
    assert set(bundle.dataset["ticker"].unique()) == {"GOOD"}


def test_no_data_at_all_raises():
    with pytest.raises(DatasetError):
        assemble_training_bundle({}, {"A": "fetch failed: boom"})


async def test_service_excludes_failed_ticker(monkeypatch):
    async def fake_get_ohlcv_cached(db, ticker, years):
        if ticker == "CCC":
            raise RuntimeError("upstream down")
        seed = {"AAA": 1, "BBB": 2}[ticker]
        bars = _bars(seed=seed)
        return SimpleNamespace(bars=bars, bar_count=len(bars), source="cache")

    monkeypatch.setattr(service, "get_ohlcv_cached", fake_get_ohlcv_cached)
    monkeypatch.setattr(service, "TICKER_UNIVERSE", ["AAA", "BBB", "CCC"])

    bundle = await service.build_training_bundle(db=None, years=5)

    assert set(bundle.dataset["ticker"].unique()) == {"AAA", "BBB"}
    assert "CCC" in bundle.excluded