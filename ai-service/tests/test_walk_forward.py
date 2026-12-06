"""Phase 7 tests: walk-forward volatility evaluation (synthetic prices, no I/O)."""
import numpy as np
import pandas as pd
import pytest

from modules.forecasting import walk_forward_volatility
from modules.forecasting.internal.constants import EMBARGO_DAYS
from modules.forecasting.internal.dataset import DatasetError
from modules.forecasting.internal.xgb_models import XgbParams

FAST = XgbParams(n_estimators=40, early_stopping_rounds=10, max_depth=2)
KW = dict(params=FAST, min_train_dates=250, test_block=80, n_boot=60)


def garch_like_frame(seed: int, n: int = 900) -> pd.DataFrame:
    """Prices whose volatility mean-reverts slowly, so there is something to learn."""
    rng = np.random.default_rng(seed)
    log_vol = np.empty(n)
    log_vol[0] = np.log(0.01)
    for t in range(1, n):
        log_vol[t] = 0.97 * log_vol[t - 1] + 0.03 * np.log(0.01) + 0.15 * rng.normal()
    rets = np.exp(log_vol) * rng.normal(size=n)
    close = 100 * np.exp(np.cumsum(rets))
    spread = np.exp(log_vol) * 1.5
    idx = pd.bdate_range("2015-01-01", periods=n)
    return pd.DataFrame(
        {
            "adj_close": close,
            "high": close * (1 + spread),
            "low": close * (1 - spread),
            "volume": rng.integers(1_000, 2_000, n).astype(float),
        },
        index=idx,
    )


@pytest.fixture(scope="module")
def frames():
    return {f"T{i}": garch_like_frame(i) for i in range(3)}


@pytest.fixture(scope="module")
def report(frames):
    return walk_forward_volatility(frames, **KW)


def test_report_has_consistent_structure(report):
    assert report["n_folds"] == len(report["folds"]) >= 3
    assert report["n_test_samples"] == sum(f["n_test_samples"] for f in report["folds"])
    assert report["mae_gain"] == pytest.approx(report["mae_persistence"] - report["mae_xgboost"])
    lo, hi = report["mae_gain_ci95"]
    assert lo <= report["mae_gain"] <= hi
    assert report["folds_won"] == sum(1 for f in report["folds"] if f["gain"] > 0)
    assert report["win_fraction"] == pytest.approx(report["folds_won"] / report["n_folds"])
    assert isinstance(report["xgboost_beats_persistence"], bool)
    assert set(report["ar1_baseline"]) >= {"mae", "xgboost_mae_gain_ci95", "xgboost_beats_ar1"}


def test_test_blocks_are_ordered_disjoint_and_train_grows(report):
    folds = report["folds"]
    for earlier, later in zip(folds, folds[1:]):
        assert earlier["test_end"] < later["test_start"]
        assert later["n_train_dates"] > earlier["n_train_dates"]  # expanding window


def test_training_never_reaches_within_the_embargo_of_a_test_block(report, frames):
    dates = pd.bdate_range("2015-01-01", periods=900)
    for fold in report["folds"]:
        test_start_pos = dates.get_loc(pd.Timestamp(fold["test_start"]))
        assert fold["n_train_dates"] <= test_start_pos - EMBARGO_DAYS


def test_the_verdict_follows_the_preregistered_rule(report):
    lo, _hi = report["mae_gain_ci95"]
    expected = lo > 0 and report["win_fraction"] >= report["rule"]["min_win_fraction"]
    assert report["xgboost_beats_persistence"] is expected


def test_is_deterministic(frames, report):
    again = walk_forward_volatility(frames, **KW)
    assert again["mae_xgboost"] == report["mae_xgboost"]
    assert again["mae_gain_ci95"] == report["mae_gain_ci95"]


def test_a_fold_cannot_see_the_future(frames, report):
    """Scrambling prices long after the first fold must leave the first fold unchanged."""
    scrambled = {}
    for t, frame in frames.items():
        f = frame.copy()
        cut = int(len(f) * 0.75)
        rng = np.random.default_rng(99)
        f.iloc[cut:, f.columns.get_loc("adj_close")] *= np.exp(rng.normal(0, 0.5, len(f) - cut))
        scrambled[t] = f
    other = walk_forward_volatility(scrambled, **KW)
    first, first_other = report["folds"][0], other["folds"][0]
    assert first["test_start"] == first_other["test_start"]
    assert first["mae_xgboost"] == first_other["mae_xgboost"]
    assert first["mae_persistence"] == first_other["mae_persistence"]


def test_too_little_history_is_refused(frames):
    with pytest.raises(DatasetError, match="too few"):
        walk_forward_volatility(frames, **{**KW, "min_train_dates": 5_000})
