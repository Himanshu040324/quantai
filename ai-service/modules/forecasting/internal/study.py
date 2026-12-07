"""Leak-free walk-forward harness for the ML study (docs/ML_Study_Protocol.md).

Pure: price frames in, prediction tables out. No I/O.

Every model in a fold is fitted on the SAME rows (the fit portion) and predicts the SAME test
rows, so any difference between models is the model's, not the data's. The validation portion
is used only to choose a penalty. Folds are expanding-window with an embargo of one horizon
between fit, validation and test, so no training target reaches into the test block.

Stage 9.2a covers the baselines and the two linear candidates; 9.2b adds XGBoost (production
hyper-parameters, early stopping on the validation rows only) and the ensemble (plain mean of the
candidates present). The LSTM is trained separately on Colab and merged in as one more column.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd

from modules.forecasting.internal.constants import EMBARGO_DAYS, TRADING_DAYS_PER_YEAR
from modules.forecasting.internal.dataset import DatasetError, FeatureScaler, build_panel
from modules.forecasting.internal.features import FEATURE_COLUMNS
from modules.forecasting.internal.study_models import (
    LinearModel,
    elastic_net_fit,
    ridge_fit,
    select_by_validation,
)
from modules.forecasting.internal.training_config import VOL_FLOOR
from modules.forecasting.internal.windows import VOL_COLUMN
from modules.forecasting.internal.xgb_models import (
    XgbParams,
    apply_log_ratio,
    fit_vol_regressor,
    vol_log_ratio,
)

logger = logging.getLogger("quantai.forecasting.study")

RETURN_TARGET = "fwd_return"
VOL_TARGET = "fwd_vol"

RETURN_BASELINES = ("hist_mean", "zero")
VOL_BASELINES = ("persistence", "ar1_logvol", "ewma")
LINEAR_CANDIDATES = ("ridge", "elastic_net")
TREE_CANDIDATES = ("xgboost",)
ENSEMBLE_MEMBERS = ("ridge", "elastic_net", "xgboost")

# Fixed in the protocol; never tuned on test data.
RIDGE_GRID = (1.0, 10.0, 100.0, 1000.0, 10000.0)
ENET_GRID = (1e-5, 1e-4, 1e-3, 1e-2)
ENET_L1_RATIO = 0.5
EWMA_LAMBDA = 0.94


@dataclass(frozen=True)
class StudyConfig:
    min_train_dates: int = 750   # about three years
    test_block: int = 126       # about six months
    val_fraction: float = 0.15
    embargo: int = EMBARGO_DAYS


@dataclass(frozen=True)
class FoldSpec:
    index: int
    fit_end: int      # exclusive position in the date list
    val_start: int
    val_end: int      # exclusive
    test_start: int
    test_end: int     # exclusive


@dataclass(frozen=True)
class StudyResult:
    returns: pd.DataFrame   # columns: date, ticker, fold, actual, one column per model
    vol: pd.DataFrame
    folds: list[dict]
    excluded: dict[str, str]


def make_folds(n_dates: int, cfg: StudyConfig = StudyConfig()) -> list[FoldSpec]:
    needed = cfg.min_train_dates + cfg.embargo + cfg.test_block
    if n_dates < needed:
        raise DatasetError(f"{n_dates} dates is too few for walk-forward (need {needed})")
    folds: list[FoldSpec] = []
    test_start = cfg.min_train_dates + cfg.embargo
    while test_start + 1 <= n_dates:
        test_end = min(test_start + cfg.test_block, n_dates)
        if test_end - test_start < 20:   # a stub block is too small to mean anything
            break
        train_end = test_start - cfg.embargo
        n_val = max(int(train_end * cfg.val_fraction), 40)
        val_start = train_end - n_val
        fit_end = val_start - cfg.embargo
        folds.append(FoldSpec(len(folds), fit_end, val_start, train_end, test_start, test_end))
        test_start = test_end
    if not folds:
        raise DatasetError("no folds could be formed")
    return folds


def add_ewma_vol(
    panel: pd.DataFrame, frames: Mapping[str, pd.DataFrame], lam: float = EWMA_LAMBDA
) -> pd.DataFrame:
    """Add `ewma_vol`: RiskMetrics-style annualised volatility, known at the close of each date.

    var_t = lam * var_{t-1} + (1 - lam) * r_t^2 uses returns up to and including t only, and has
    no fitted parameter, so it needs no train/test care.
    """
    out = panel.copy()
    out["ewma_vol"] = np.nan
    tickers = out["ticker"].to_numpy()
    for ticker in out["ticker"].unique():
        r = np.log(frames[ticker]["adj_close"]).diff()
        var = (r**2).ewm(alpha=1.0 - lam, adjust=False).mean()
        vol = np.sqrt(var * TRADING_DAYS_PER_YEAR)
        mask = tickers == ticker
        out.loc[mask, "ewma_vol"] = vol.reindex(out.index[mask]).to_numpy()
    if out["ewma_vol"].isna().any():
        raise DatasetError("EWMA volatility is missing for some panel rows")
    return out


def _rows(panel: pd.DataFrame, dates: pd.DatetimeIndex, first: int, last_exclusive: int) -> pd.DataFrame:
    idx = panel.index
    return panel[np.asarray((idx >= dates[first]) & (idx <= dates[last_exclusive - 1]))]


def _fit_linear(
    kind: str, x_fit: np.ndarray, y_fit: np.ndarray, x_val: np.ndarray, y_val: np.ndarray
) -> tuple[LinearModel, float]:
    if kind == "ridge":
        return select_by_validation(lambda a: ridge_fit(x_fit, y_fit, a), RIDGE_GRID, x_val, y_val)
    return select_by_validation(
        lambda a: elastic_net_fit(x_fit, y_fit, a, ENET_L1_RATIO), ENET_GRID, x_val, y_val
    )


def run_study(
    frames: Mapping[str, pd.DataFrame], cfg: StudyConfig = StudyConfig()
) -> StudyResult:
    """Run every baseline and linear candidate through the same folds."""
    built = build_panel(frames)
    panel = add_ewma_vol(built.panel, frames)
    dates = panel.index.unique().sort_values()
    folds = make_folds(len(dates), cfg)

    return_parts: list[pd.DataFrame] = []
    vol_parts: list[pd.DataFrame] = []
    fold_info: list[dict] = []

    for spec in folds:
        idx = panel.index
        fit = panel[np.asarray(idx <= dates[spec.fit_end - 1])]
        val = _rows(panel, dates, spec.val_start, spec.val_end)
        test = _rows(panel, dates, spec.test_start, spec.test_end)

        scaler = FeatureScaler.fit(fit, FEATURE_COLUMNS)
        x_fit, x_val, x_test = (scaler.transform(d).to_numpy() for d in (fit, val, test))

        # ----- returns -----
        base = {"date": test.index, "ticker": test["ticker"].to_numpy(), "fold": spec.index,
                "actual": test[RETURN_TARGET].to_numpy()}
        ticker_mean = fit.groupby("ticker")[RETURN_TARGET].mean()
        ret = pd.DataFrame(base)
        ret["hist_mean"] = test["ticker"].map(ticker_mean).fillna(fit[RETURN_TARGET].mean()).to_numpy()
        ret["zero"] = 0.0
        chosen: dict[str, float] = {}
        for kind in LINEAR_CANDIDATES:
            model, alpha = _fit_linear(kind, x_fit, fit[RETURN_TARGET].to_numpy(),
                                       x_val, val[RETURN_TARGET].to_numpy())
            ret[kind] = model.predict(x_test)
            chosen[f"return_{kind}"] = alpha
        xgb_model = fit_vol_regressor(
            x_fit, fit[RETURN_TARGET].to_numpy(dtype=float),
            x_val, val[RETURN_TARGET].to_numpy(dtype=float), XgbParams(),
        )
        ret["xgboost"] = xgb_model.predict(x_test)
        chosen["return_xgboost_iterations"] = float(xgb_model.best_iteration)
        ret["ensemble"] = ret[list(ENSEMBLE_MEMBERS)].mean(axis=1)
        return_parts.append(ret)

        # ----- volatility -----
        persist_fit = fit[VOL_COLUMN].to_numpy(dtype=float)
        persist_val = val[VOL_COLUMN].to_numpy(dtype=float)
        persist_test = test[VOL_COLUMN].to_numpy(dtype=float)
        vol = pd.DataFrame({**base, "actual": test[VOL_TARGET].to_numpy()})
        vol["persistence"] = persist_test
        slope, intercept = np.polyfit(
            np.log(np.clip(persist_fit, VOL_FLOOR, None)),
            np.log(np.clip(fit[VOL_TARGET].to_numpy(dtype=float), VOL_FLOOR, None)), 1,
        )
        vol["ar1_logvol"] = np.exp(intercept + slope * np.log(np.clip(persist_test, VOL_FLOOR, None)))
        vol["ewma"] = test["ewma_vol"].to_numpy()
        y_fit_lr = vol_log_ratio(fit[VOL_TARGET].to_numpy(), persist_fit)
        y_val_lr = vol_log_ratio(val[VOL_TARGET].to_numpy(), persist_val)
        for kind in LINEAR_CANDIDATES:
            model, alpha = _fit_linear(kind, x_fit, y_fit_lr, x_val, y_val_lr)
            vol[kind] = apply_log_ratio(persist_test, model.predict(x_test))
            chosen[f"vol_{kind}"] = alpha
        xgb_vol = fit_vol_regressor(x_fit, y_fit_lr, x_val, y_val_lr, XgbParams())
        vol["xgboost"] = apply_log_ratio(persist_test, xgb_vol.predict(x_test))
        chosen["vol_xgboost_iterations"] = float(xgb_vol.best_iteration)
        vol["ensemble"] = vol[list(ENSEMBLE_MEMBERS)].mean(axis=1)
        vol_parts.append(vol)

        fold_info.append({
            "fold": spec.index,
            "n_fit_dates": int(spec.fit_end),
            "fit_end": str(dates[spec.fit_end - 1].date()),
            "test_start": str(dates[spec.test_start].date()),
            "test_end": str(dates[spec.test_end - 1].date()),
            "n_test_rows": int(len(test)),
            "chosen_penalty": chosen,
        })
        logger.info("fold %d: test %s..%s", spec.index, fold_info[-1]["test_start"], fold_info[-1]["test_end"])

    return StudyResult(
        returns=pd.concat(return_parts, ignore_index=True),
        vol=pd.concat(vol_parts, ignore_index=True),
        folds=fold_info,
        excluded=built.excluded,
    )
