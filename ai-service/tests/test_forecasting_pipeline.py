import math

import numpy as np
import pandas as pd
import pytest

from modules.forecasting.internal.constants import EMBARGO_DAYS, HORIZON_DAYS
from modules.forecasting.internal.dataset import (
    DatasetError,
    FeatureScaler,
    build_panel,
    split_panel,
)
from modules.forecasting.internal.features import (
    FEATURE_COLUMNS,
    FeatureError,
    build_features,
    build_targets,
)


def _synthetic_prices(n: int = 400, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n)
    log_ret = rng.normal(0.0004, 0.012, n)
    close = 100.0 * np.exp(np.cumsum(log_ret))
    high = close * (1.0 + np.abs(rng.normal(0.0, 0.004, n)))
    low = close * (1.0 - np.abs(rng.normal(0.0, 0.004, n)))
    volume = rng.integers(1_000_000, 5_000_000, n).astype(float)
    return pd.DataFrame(
        {"adj_close": close, "high": high, "low": low, "volume": volume}, index=idx
    )


def test_features_have_expected_columns_and_no_nan():
    feats = build_features(_synthetic_prices())
    assert list(feats.columns) == list(FEATURE_COLUMNS)
    assert not feats.isna().any().any()
    assert len(feats) > 300


def test_features_have_no_lookahead():
    prices = _synthetic_prices(n=700)
    full = build_features(prices)
    t = full.index[400]
    truncated_prices = prices.loc[:t]
    assert len(truncated_prices) >= 252
    truncated = build_features(truncated_prices)
    pd.testing.assert_series_equal(full.loc[t], truncated.loc[t])


def test_forward_return_target_matches_definition():
    prices = _synthetic_prices()
    targets = build_targets(prices)
    i = 100
    expected = math.log(
        prices["adj_close"].iloc[i + HORIZON_DAYS] / prices["adj_close"].iloc[i]
    )
    assert targets["fwd_return"].iloc[i] == pytest.approx(expected)


def test_forward_vol_target_matches_definition():
    prices = _synthetic_prices()
    targets = build_targets(prices)
    i = 100
    daily = np.diff(np.log(prices["adj_close"].to_numpy()))
    window = daily[i : i + HORIZON_DAYS]
    expected = window.std(ddof=1) * math.sqrt(252)
    assert targets["fwd_vol"].iloc[i] == pytest.approx(expected)


def test_targets_nan_only_in_final_horizon():
    targets = build_targets(_synthetic_prices())
    assert targets["fwd_return"].iloc[-HORIZON_DAYS:].isna().all()
    assert targets["fwd_return"].iloc[-HORIZON_DAYS - 1] == targets[
        "fwd_return"
    ].iloc[-HORIZON_DAYS - 1]


def test_missing_column_rejected():
    prices = _synthetic_prices().drop(columns=["volume"])
    with pytest.raises(FeatureError):
        build_features(prices)


def test_unsorted_index_rejected():
    prices = _synthetic_prices().iloc[::-1]
    with pytest.raises(FeatureError):
        build_features(prices)


def test_short_history_rejected():
    with pytest.raises(FeatureError):
        build_features(_synthetic_prices(n=100))


def test_panel_excludes_short_ticker_and_reports_it():
    result = build_panel(
        {"GOOD": _synthetic_prices(), "SHORT": _synthetic_prices(n=100)}
    )
    assert set(result.panel["ticker"].unique()) == {"GOOD"}
    assert "SHORT" in result.excluded


def test_trend_label_matches_forward_return():
    panel = build_panel({"A": _synthetic_prices()}).panel
    assert ((panel["fwd_return"] > 0).astype(int) == panel["trend_up"]).all()


def test_split_is_chronological_with_embargo():
    panel = build_panel(
        {"A": _synthetic_prices(n=900, seed=1), "B": _synthetic_prices(n=900, seed=2)}
    ).panel
    splits = split_panel(panel)
    dates = panel.index.unique().sort_values()

    assert splits.train.index.max() < splits.val.index.min()
    assert splits.val.index.max() < splits.test.index.min()

    gap_train_val = dates.get_loc(splits.val.index.min()) - dates.get_loc(
        splits.train.index.max()
    )
    gap_val_test = dates.get_loc(splits.test.index.min()) - dates.get_loc(
        splits.val.index.max()
    )
    assert gap_train_val > EMBARGO_DAYS
    assert gap_val_test > EMBARGO_DAYS
    assert len(splits.train) + len(splits.val) + len(splits.test) < len(panel)


def test_split_rejects_insufficient_history():
    panel = build_panel({"A": _synthetic_prices(n=400)}).panel
    with pytest.raises(DatasetError):
        split_panel(panel)


def test_scaler_fit_on_train_centres_train():
    panel = build_panel(
        {"A": _synthetic_prices(n=900, seed=1), "B": _synthetic_prices(n=900, seed=2)}
    ).panel
    splits = split_panel(panel)
    scaler = FeatureScaler.fit(splits.train)
    scaled = scaler.transform(splits.train)
    assert scaled.mean().abs().max() < 0.05


def test_scaler_roundtrip():
    panel = build_panel({"A": _synthetic_prices(n=900)}).panel
    scaler = FeatureScaler.fit(panel)
    restored = FeatureScaler.from_dict(scaler.to_dict())
    pd.testing.assert_frame_equal(scaler.transform(panel), restored.transform(panel))