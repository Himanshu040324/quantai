import math

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("xgboost")

from modules.forecasting.internal.windows import (  # noqa: E402
    MOMENTUM_COLUMN,
    VOL_COLUMN,
    WindowedSplit,
)
from modules.forecasting.internal.xgb_evaluation import (  # noqa: E402
    auc_score,
    evaluate_trend,
    evaluate_vol,
)
from modules.forecasting.internal.xgb_models import (  # noqa: E402
    XgbModelError,
    XgbParams,
    apply_log_ratio,
    fit_trend_classifier,
    fit_vol_regressor,
    predict_trend_proba,
    predict_vol,
    tabular_feature_names,
    tabular_features,
    vol_log_ratio,
)

LOOKBACK = 5
N_FEATURES = 3
PARAMS = XgbParams(n_estimators=200, early_stopping_rounds=20)


def _split(n_dates: int, seed: int) -> WindowedSplit:
    """Two tickers per date. Planted signals:
    - fwd_return = 0.03 * x[:, -1, 1] + noise            (trend is learnable)
    - fwd_vol mean-reverts toward 0.3 from vol_20d        (persistence is beatable)
    """
    rng = np.random.default_rng(seed)
    n = n_dates * 2
    dates = pd.bdate_range("2021-01-01", periods=n_dates).repeat(2)
    vol = rng.uniform(0.1, 0.5, n)
    x = rng.normal(size=(n, LOOKBACK, N_FEATURES)).astype(np.float32)
    x[:, :, 0] = vol[:, None]
    fwd_ret = 0.03 * x[:, -1, 1] + rng.normal(0.0, 0.02, n)
    fwd_vol = 0.3 + 0.5 * (vol - 0.3) + rng.normal(0.0, 0.01, n)
    meta = pd.DataFrame(
        {
            "date": dates,
            "ticker": np.tile(["A", "B"], n_dates),
            MOMENTUM_COLUMN: rng.normal(0.0, 0.05, n),
            VOL_COLUMN: vol,
        }
    )
    return WindowedSplit(
        x=x,
        y=np.column_stack([fwd_ret, fwd_vol]),
        trend_up=(fwd_ret > 0).astype(int),
        meta=meta,
    )


def test_tabular_features_shape_and_names():
    split = _split(10, seed=0)
    tab = tabular_features(split.x)
    names = tabular_feature_names(["a", "b", "c"])
    assert tab.shape == (len(split), 3 * N_FEATURES)
    assert names[0] == "a__last" and names[N_FEATURES] == "a__mean"
    assert names[-1] == "c__std" and len(names) == tab.shape[1]
    np.testing.assert_allclose(tab[:, 0], split.x[:, -1, 0])


def test_tabular_features_rejects_wrong_rank():
    with pytest.raises(XgbModelError):
        tabular_features(np.zeros((4, 3)))


def test_auc_known_values():
    labels = np.array([0, 0, 1, 1])
    assert auc_score(labels, np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)
    assert auc_score(labels, np.array([0.9, 0.8, 0.2, 0.1])) == pytest.approx(0.0)
    assert auc_score(labels, np.full(4, 0.5)) == pytest.approx(0.5)
    assert math.isnan(auc_score(np.ones(4, dtype=int), np.arange(4.0)))


def test_vol_log_ratio_roundtrip():
    persistence = np.array([0.1, 0.25, 0.6])
    fwd = np.array([0.15, 0.2, 0.55])
    restored = apply_log_ratio(persistence, vol_log_ratio(fwd, persistence))
    np.testing.assert_allclose(restored, fwd)


def test_trend_classifier_learns_planted_signal():
    train, val, test = _split(400, 1), _split(100, 2), _split(150, 3)
    model = fit_trend_classifier(
        tabular_features(train.x), train.trend_up,
        tabular_features(val.x), val.trend_up, PARAMS,
    )
    proba = predict_trend_proba(model, tabular_features(test.x))
    result = evaluate_trend(train, test, proba)
    assert result["accuracy"] > 0.6
    assert result["auc"] > 0.65
    assert result["acc_ci_low"] <= result["accuracy"] <= result["acc_ci_high"]


def test_vol_regressor_beats_persistence_on_mean_reverting_data():
    train, val, test = _split(400, 1), _split(100, 2), _split(150, 3)
    persistence = {k: s.meta[VOL_COLUMN].to_numpy(dtype=float) for k, s in
                   (("train", train), ("val", val), ("test", test))}
    model = fit_vol_regressor(
        tabular_features(train.x), vol_log_ratio(train.y[:, 1], persistence["train"]),
        tabular_features(val.x), vol_log_ratio(val.y[:, 1], persistence["val"]), PARAMS,
    )
    pred = predict_vol(model, tabular_features(test.x), persistence["test"])
    assert (pred > 0).all()
    _, verdict = evaluate_vol(train, test, pred)
    assert verdict["mae_gain"] > 0
    assert verdict["beats_persistence"] is True


def test_single_class_training_labels_rejected():
    train, val = _split(50, 1), _split(30, 2)
    with pytest.raises(XgbModelError):
        fit_trend_classifier(
            tabular_features(train.x), np.ones(len(train), dtype=int),
            tabular_features(val.x), val.trend_up, PARAMS,
        )


def test_evaluators_reject_shape_mismatch():
    train, test = _split(50, 1), _split(50, 3)
    with pytest.raises(ValueError):
        evaluate_trend(train, test, np.zeros(3))
    with pytest.raises(ValueError):
        evaluate_vol(train, test, np.zeros(3))