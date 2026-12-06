"""Walk-forward evaluation of the XGBoost volatility model against persistence (Phase 7).

Pure: price frames in, a report dict out. No I/O, so it is testable and portable.

Procedure (expanding window, refit every fold, nothing tuned per fold):
  * Test dates are cut into consecutive blocks of `test_block` dates.
  * For each block, the model sees only dates at least EMBARGO_DAYS before the block starts
    (so no training target's forward window reaches into the block).
  * The last `val_fraction` of those dates, again separated by an embargo, is used for XGBoost
    early stopping only; the scaler is fitted on the fit portion alone.
  * Hyper-parameters are the production defaults and the seed is fixed.

A second, informational baseline is a two-parameter AR(1) in log volatility fitted on the same
fit rows (mean reversion without any machine learning). It separates "better than raw
persistence" from "better than a trivial mean-reverting fix".

Verdict rule, fixed BEFORE running: XGBoost volatility "beats persistence" only if the pooled
MAE gain has a 95% block-bootstrap interval entirely above zero AND it wins in at least
`MIN_WIN_FRACTION` of folds. Anything less leaves the production gate closed.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd

from modules.forecasting.internal.bundle import (
    SPLIT_COLUMN,
    SPLIT_EMBARGO,
    SPLIT_TEST,
    SPLIT_TRAIN,
    SPLIT_VAL,
)
from modules.forecasting.internal.constants import EMBARGO_DAYS
from modules.forecasting.internal.dataset import DatasetError, FeatureScaler, build_panel
from modules.forecasting.internal.features import FEATURE_COLUMNS
from modules.forecasting.internal.metrics import block_bootstrap_mean_ci
from modules.forecasting.internal.windows import VOL_COLUMN, build_windows
from modules.forecasting.internal.xgb_models import (
    XgbParams,
    fit_vol_regressor,
    predict_vol,
    tabular_features,
    vol_log_ratio,
)

logger = logging.getLogger("quantai.forecasting.walk_forward")

MIN_WIN_FRACTION = 0.6
DEFAULT_MIN_TRAIN_DATES = 750   # about three years
DEFAULT_TEST_BLOCK = 126        # about six months
DEFAULT_VAL_FRACTION = 0.15


@dataclass(frozen=True)
class FoldResult:
    test_start: str
    test_end: str
    n_train_dates: int
    n_test_samples: int
    mae_persistence: float
    mae_xgboost: float
    mae_ar1: float

    @property
    def gain(self) -> float:
        return self.mae_persistence - self.mae_xgboost


def _label(panel: pd.DataFrame, dates: pd.DatetimeIndex, fit_end: int, val_start: int,
           val_end: int, test_start: int, test_end: int) -> pd.DataFrame:
    labels = np.full(len(panel), SPLIT_EMBARGO, dtype=object)
    idx = panel.index
    labels[np.asarray(idx <= dates[fit_end - 1])] = SPLIT_TRAIN
    labels[np.asarray((idx >= dates[val_start]) & (idx <= dates[val_end - 1]))] = SPLIT_VAL
    labels[np.asarray((idx >= dates[test_start]) & (idx <= dates[test_end - 1]))] = SPLIT_TEST
    out = panel.copy()
    out[SPLIT_COLUMN] = labels
    return out


def walk_forward_volatility(
    frames: Mapping[str, pd.DataFrame],
    params: XgbParams | None = None,
    min_train_dates: int = DEFAULT_MIN_TRAIN_DATES,
    test_block: int = DEFAULT_TEST_BLOCK,
    val_fraction: float = DEFAULT_VAL_FRACTION,
    n_boot: int = 2000,
) -> dict:
    """Evaluate XGBoost volatility vs persistence over expanding-window folds."""
    params = params or XgbParams()
    panel_result = build_panel(frames)
    panel = panel_result.panel
    dates = panel.index.unique().sort_values()
    n = len(dates)
    if n < min_train_dates + EMBARGO_DAYS + test_block:
        raise DatasetError(f"{n} dates is too few for walk-forward (need {min_train_dates + EMBARGO_DAYS + test_block})")

    folds: list[FoldResult] = []
    pooled_dates: list[np.ndarray] = []
    pooled_pers_err: list[np.ndarray] = []
    pooled_xgb_err: list[np.ndarray] = []
    pooled_ar1_err: list[np.ndarray] = []

    test_start = min_train_dates + EMBARGO_DAYS
    while test_start + 1 <= n:
        test_end = min(test_start + test_block, n)
        if test_end - test_start < 20:  # a stub block is too small to mean anything
            break
        train_end = test_start - EMBARGO_DAYS                 # exclusive
        n_val = max(int(train_end * val_fraction), 40)
        val_end = train_end
        val_start = val_end - n_val
        fit_end = val_start - EMBARGO_DAYS                    # exclusive

        labelled = _label(panel, dates, fit_end, val_start, val_end, test_start, test_end)
        scaler = FeatureScaler.fit(labelled[labelled[SPLIT_COLUMN] == SPLIT_TRAIN], FEATURE_COLUMNS)
        windows = build_windows(labelled, scaler)
        tr, va, te = windows.splits[SPLIT_TRAIN], windows.splits[SPLIT_VAL], windows.splits[SPLIT_TEST]

        x_tr, x_va, x_te = (tabular_features(w.x) for w in (tr, va, te))
        persist = {k: w.meta[VOL_COLUMN].to_numpy(dtype=float) for k, w in (("tr", tr), ("va", va), ("te", te))}
        model = fit_vol_regressor(
            x_tr, vol_log_ratio(tr.y[:, 1], persist["tr"]),
            x_va, vol_log_ratio(va.y[:, 1], persist["va"]),
            params,
        )
        actual = te.y[:, 1]
        pred = predict_vol(model, x_te, persist["te"])
        pers_err = np.abs(actual - persist["te"])
        xgb_err = np.abs(actual - pred)

        # AR(1) in log volatility: log(fwd) = a + b*log(vol_20d), least squares on the fit rows.
        b, a = np.polyfit(np.log(np.clip(persist["tr"], 1e-4, None)),
                          np.log(np.clip(tr.y[:, 1], 1e-4, None)), 1)
        ar1_pred = np.exp(a + b * np.log(np.clip(persist["te"], 1e-4, None)))
        ar1_err = np.abs(actual - ar1_pred)

        folds.append(
            FoldResult(
                test_start=str(dates[test_start].date()),
                test_end=str(dates[test_end - 1].date()),
                n_train_dates=int(fit_end),
                n_test_samples=int(len(actual)),
                mae_persistence=float(pers_err.mean()),
                mae_xgboost=float(xgb_err.mean()),
                mae_ar1=float(ar1_err.mean()),
            )
        )
        pooled_dates.append(te.meta["date"].to_numpy())
        pooled_pers_err.append(pers_err)
        pooled_xgb_err.append(xgb_err)
        pooled_ar1_err.append(ar1_err)
        logger.info("fold %d: %s..%s gain %+.4f", len(folds), folds[-1].test_start, folds[-1].test_end, folds[-1].gain)
        test_start = test_end

    if not folds:
        raise DatasetError("no folds could be formed")

    dates_all = np.concatenate(pooled_dates)
    pers = np.concatenate(pooled_pers_err)
    xgbe = np.concatenate(pooled_xgb_err)
    ar1e = np.concatenate(pooled_ar1_err)
    gain_per_sample = pers - xgbe
    lo, hi = block_bootstrap_mean_ci(gain_per_sample, dates_all, n_boot=n_boot, seed=42)
    ar1_gain = ar1e - xgbe  # positive = XGBoost better than the AR(1) baseline
    ar1_lo, ar1_hi = block_bootstrap_mean_ci(ar1_gain, dates_all, n_boot=n_boot, seed=42)
    ar1_wins = sum(1 for f in folds if f.mae_ar1 - f.mae_xgboost > 0)
    wins = sum(1 for f in folds if f.gain > 0)
    win_fraction = wins / len(folds)
    beats = lo > 0 and win_fraction >= MIN_WIN_FRACTION

    return {
        "n_folds": len(folds),
        "n_test_samples": int(len(gain_per_sample)),
        "first_test_date": folds[0].test_start,
        "last_test_date": folds[-1].test_end,
        "mae_persistence": float(pers.mean()),
        "mae_xgboost": float(xgbe.mean()),
        "mae_gain": float(gain_per_sample.mean()),
        "mae_gain_ci95": [lo, hi],
        "relative_gain": float(gain_per_sample.mean() / pers.mean()),
        "folds_won": wins,
        "win_fraction": win_fraction,
        "rule": {
            "min_win_fraction": MIN_WIN_FRACTION,
            "requires_ci_lower_bound_above_zero": True,
        },
        "xgboost_beats_persistence": bool(beats),
        "ar1_baseline": {
            "mae": float(ar1e.mean()),
            "xgboost_mae_gain": float(ar1_gain.mean()),
            "xgboost_mae_gain_ci95": [ar1_lo, ar1_hi],
            "folds_xgboost_won": ar1_wins,
            "xgboost_beats_ar1": bool(ar1_lo > 0 and ar1_wins / len(folds) >= MIN_WIN_FRACTION),
        },
        "excluded_tickers": panel_result.excluded,
        "params": {
            "n_estimators": params.n_estimators, "learning_rate": params.learning_rate,
            "max_depth": params.max_depth, "seed": params.seed,
        },
        "folds": [
            {**f.__dict__, "gain": f.gain, "gain_vs_ar1": f.mae_ar1 - f.mae_xgboost} for f in folds
        ],
    }
