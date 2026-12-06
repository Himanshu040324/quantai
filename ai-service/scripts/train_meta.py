"""
Fit and evaluate the Phase 4 meta-model (Step 4.6): a ridge blend of the LSTM
return forecast and the XGBoost trend edge into one 20-day expected return.

Needs the outputs of 4.3 / 4.4 (models_out_lstm/lstm.pt, models_out_xgb/xgb_trend.json).

From ai-service/ (or the unzipped Colab bundle root):
    python -m scripts.train_meta              # validation-only (cross-validated)
    python -m scripts.train_meta --final      # ALSO evaluates test, once

Method: the meta-model is fit on the base models' OUT-OF-SAMPLE predictions on
the validation split (train-split predictions are in-sample). Its reported
validation skill comes from blocked expanding-window cross-validation with an
embargo, compared with baselines on exactly the same rows. The saved model is
then refit on all of validation. Base models early-stop on validation, so
those numbers are mildly optimistic; only the --final test run is clean.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from modules.forecasting.internal.base_predictions import lstm_predict, xgb_trend_proba
from modules.forecasting.internal.dataset import FeatureScaler
from modules.forecasting.internal.meta_evaluation import evaluate_meta_forecast
from modules.forecasting.internal.meta_model import (
    CV_EMBARGO_CALENDAR_DAYS,
    CV_FOLDS,
    META_FEATURES,
    RIDGE_ALPHA_PER_SAMPLE,
    build_meta_features,
    cross_val_predict,
    fit_ridge_meta,
)
from modules.forecasting.internal.windows import MOMENTUM_COLUMN, WindowedSplit, build_windows

logger = logging.getLogger("quantai.forecasting.train_meta")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("training_data"))
    p.add_argument("--lstm", type=Path, default=Path("models_out_lstm/lstm.pt"))
    p.add_argument("--xgb-trend", type=Path, default=Path("models_out_xgb/xgb_trend.json"))
    p.add_argument("--out-dir", type=Path, default=Path("models_out_meta"))
    p.add_argument("--folds", type=int, default=CV_FOLDS)
    p.add_argument("--alpha-per-sample", type=float, default=RIDGE_ALPHA_PER_SAMPLE)
    p.add_argument("--final", action="store_true", help="also evaluate the test split")
    return p.parse_args()


def _clean(obj):
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        value = float(obj)
        return None if np.isnan(value) else value
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def _meta_inputs(split: WindowedSplit, args) -> np.ndarray:
    lstm_ret = lstm_predict(split.x, args.lstm)[:, 0]
    proba = xgb_trend_proba(split.x, args.xgb_trend)
    return build_meta_features(lstm_ret, proba)


def _print_report(title: str, result: dict) -> None:
    print(f"\n=== {title}: {result['n_samples']} samples, {result['n_dates']} dates ===")
    print(f"{'model':<14}{'dir_acc':>8}{'95% CI':>18}{'IC':>8}{'MAE':>9}{'RMSE':>9}{'R2 v mean':>11}")
    for name, m in result["return"].items():
        ci = "[{:.3f}, {:.3f}]".format(m["dir_ci_low"], m["dir_ci_high"])
        ic = "  n/a" if np.isnan(m["ic"]) else f"{m['ic']:>8.3f}"
        print(
            f"{name:<14}{m['directional_accuracy']:>8.3f}{ci:>18}{ic:>8}"
            f"{m['mae']:>9.4f}{m['rmse']:>9.4f}{m['r2_vs_train_mean']:>11.3f}"
        )
    v = result["meta_vs_train_mean"]
    print(
        f"meta vs train-mean: MSE gain {v['mse_gain']:+.6f} "
        f"CI [{v['mse_gain_ci_low']:+.6f}, {v['mse_gain_ci_high']:+.6f}]  "
        f"-> has_skill = {v['has_skill']}"
    )


def _evaluate(actual, dates, meta_pred, train_mean, momentum, lstm_ret) -> dict:
    return evaluate_meta_forecast(
        actual,
        dates,
        {
            "train_mean": np.full(len(actual), train_mean),
            "momentum_20d": momentum,
            "lstm": lstm_ret,
            "meta": meta_pred,
        },
        reference=np.full(len(actual), train_mean),
    )


def main() -> int:
    args = _parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    dataset = pd.read_csv(args.data_dir / "dataset.csv", index_col="date", parse_dates=True)
    scaler = FeatureScaler.from_dict(
        json.loads((args.data_dir / "scaler.json").read_text(encoding="utf-8"))
    )
    windowed = build_windows(dataset, scaler)
    train, val, test = (windowed.splits[s] for s in ("train", "val", "test"))
    train_mean = float(train.y[:, 0].mean())

    val_x = _meta_inputs(val, args)
    val_y = val.y[:, 0]
    val_dates = val.meta["date"].to_numpy()

    # --- cross-validated skill on validation ---
    cv_pred, covered = cross_val_predict(
        val_x, val_y, val_dates, args.folds, CV_EMBARGO_CALENDAR_DAYS, args.alpha_per_sample,
        anchor=train_mean,
    )
    cv_result = _evaluate(
        val_y[covered],
        val_dates[covered],
        cv_pred[covered],
        train_mean,
        val.meta[MOMENTUM_COLUMN].to_numpy()[covered],
        val_x[covered, 0],
    )
    _print_report("VALIDATION, cross-validated (out-of-sample rows only)", cv_result)
    results = {"val_cv": cv_result}

    # --- final fit on all of validation ---
    model = fit_ridge_meta(val_x, val_y, args.alpha_per_sample, anchor=train_mean)
    print("\nfitted meta-model (slope per raw feature unit):")
    print(f"  intercept (train-mean anchor): {model.intercept:+.5f}")
    for name, slope in model.raw_coefficients().items():
        print(f"  {name:<16}{slope:+.5f}   (standardised coef {model.coef[META_FEATURES.index(name)]:+.5f})")

    if args.final:
        test_x = _meta_inputs(test, args)
        test_result = _evaluate(
            test.y[:, 0],
            test.meta["date"].to_numpy(),
            model.predict(test_x),
            train_mean,
            test.meta[MOMENTUM_COLUMN].to_numpy(),
            test_x[:, 0],
        )
        _print_report("TEST (final, report this)", test_result)
        results["test"] = test_result
    else:
        print("\nTest split not evaluated. Pass --final once, when tuning is finished.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "meta.json").write_text(
        json.dumps(
            _clean(
                {
                    "model": model.to_dict(),
                    "train_mean_return": train_mean,
                    "has_skill_cv": cv_result["meta_vs_train_mean"]["has_skill"],
                    "target": "fwd_return (20 trading days)",
                    "fit_on": "validation split, out-of-sample base predictions",
                    "cv": {
                        "folds": args.folds,
                        "embargo_calendar_days": CV_EMBARGO_CALENDAR_DAYS,
                        "alpha_per_sample": args.alpha_per_sample,
                    },
                    "results": results,
                }
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    logger.info("Saved %s", (args.out_dir / "meta.json").resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
