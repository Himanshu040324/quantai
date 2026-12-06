"""
Phase 4 FINAL evaluation: every model, once, on the untouched test split.

Scores the EXPORTED artifacts in <repo>/models (what POST /forecast serves),
not the training-time files, and retrains nothing. All models go through the
same evaluators and baselines used on validation in Steps 4.3 / 4.4 / 4.6.

From ai-service/:
    python -m scripts.final_evaluation

Run it ONCE. Looking at test results and then changing a model turns the test
split into a second validation set. To protect that, the script writes
reports/phase4_final_test_metrics.json and refuses to run again unless
--force is given (and says so in the report if it was).

Not covered: sentiment. Only ~30 days of headlines exist, so there is no
historical sentiment to score against test-period returns.
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from modules.forecasting.internal.baselines import return_baselines, vol_baselines
from modules.forecasting.internal.dataset import FeatureScaler
from modules.forecasting.internal.evaluation import evaluate_split
from modules.forecasting.internal.inference import ForecastModels, load_models, lstm_forward
from modules.forecasting.internal.meta_evaluation import evaluate_meta_forecast
from modules.forecasting.internal.meta_model import build_meta_features
from modules.forecasting.internal.serving_config import DEFAULT_MODELS_DIR
from modules.forecasting.internal.windows import MOMENTUM_COLUMN, VOL_COLUMN, build_windows
from modules.forecasting.internal.xgb_evaluation import evaluate_vol, evaluate_xgb
from modules.forecasting.internal.xgb_models import predict_trend_proba, predict_vol, tabular_features

logger = logging.getLogger("quantai.forecasting.final")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("training_data"))
    p.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    p.add_argument("--out", type=Path, default=Path("reports/phase4_final_test_metrics.json"))
    p.add_argument("--force", action="store_true", help="re-run even though a final report exists")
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


def evaluate_exported_models(models: ForecastModels, train, test) -> dict:
    """Score the served artifacts on `test`. Pure given its inputs (testable)."""
    cfg = models.lstm_config
    z = lstm_forward(test.x, models.lstm_weights, int(cfg["num_layers"]))
    lstm_raw = z * np.asarray(cfg["y_std"]) + np.asarray(cfg["y_mean"])

    tab = tabular_features(test.x)
    proba = predict_trend_proba(models.trend_model, tab)
    persistence = test.meta[VOL_COLUMN].to_numpy(dtype=float)
    xgb_vol = predict_vol(models.vol_model, tab, persistence)
    meta_ret = models.meta.predict(build_meta_features(lstm_raw[:, 0], proba))

    dates = test.meta["date"].to_numpy()
    train_mean = float(train.y[:, 0].mean())
    served = (
        meta_ret if models.meta_has_skill else np.full(len(test), models.prior_mean_return)
    )
    returns = evaluate_meta_forecast(
        test.y[:, 0],
        dates,
        {
            "train_mean": np.full(len(test), train_mean),
            "momentum_20d": test.meta[MOMENTUM_COLUMN].to_numpy(dtype=float),
            "lstm": lstm_raw[:, 0],
            "meta": meta_ret,
            "served": served,
        },
        reference=np.full(len(test), train_mean),
        meta_key="meta",
    )
    _, lstm_vol_verdict = evaluate_vol(train, test, lstm_raw[:, 1])
    return {
        "return_forecasts": returns,
        "served_return_source": "meta_model" if models.meta_has_skill else "prior_mean",
        "lstm_and_baselines": evaluate_split(train, test, lstm_raw),
        "xgboost": evaluate_xgb(train, test, proba, xgb_vol),
        "lstm_vol_vs_persistence": lstm_vol_verdict,
        "served_vol_source": "xgboost" if models.xgb_vol_beats_persistence else "persistence",
    }


def _print_summary(result: dict, n_samples: int, n_dates: int) -> None:
    print(f"\n=== TEST SPLIT (final): {n_samples} samples, {n_dates} dates ===")
    print(f"served return source: {result['served_return_source']}; "
          f"served vol source: {result['served_vol_source']}")
    print(f"\n{'20-day return':<14}{'dir_acc':>8}{'95% CI':>18}{'IC':>8}{'RMSE':>9}{'R2 v mean':>11}")
    for name, m in result["return_forecasts"]["return"].items():
        ci = "[{:.3f}, {:.3f}]".format(m["dir_ci_low"], m["dir_ci_high"])
        ic = "     n/a" if np.isnan(m["ic"]) else f"{m['ic']:>8.3f}"
        print(f"{name:<14}{m['directional_accuracy']:>8.3f}{ci:>18}{ic}{m['rmse']:>9.4f}{m['r2_vs_train_mean']:>11.3f}")
    v = result["return_forecasts"]["meta_vs_train_mean"]
    print(f"meta vs train-mean MSE gain {v['mse_gain']:+.6f} "
          f"CI [{v['mse_gain_ci_low']:+.6f}, {v['mse_gain_ci_high']:+.6f}] -> has_skill={v['has_skill']}")

    t = result["xgboost"]["trend"]
    print(f"\nXGBoost trend: acc {t['accuracy']:.3f} [{t['acc_ci_low']:.3f}, {t['acc_ci_high']:.3f}] "
          f"vs majority {t['majority_accuracy']:.3f}; AUC {t['auc']:.3f}; Brier {t['brier']:.4f} "
          f"(base-rate {t['brier_base_rate']:.4f}); predicts up for {t['pred_up_share']:.0%}")
    for label, verdict in (("XGBoost vol", result["xgboost"]["vol_vs_persistence"]),
                           ("LSTM vol", result["lstm_vol_vs_persistence"])):
        print(f"{label} vs persistence: R2 {verdict['r2_vs_persistence']:+.3f}, "
              f"MAE gain {verdict['mae_gain']:+.5f} "
              f"CI [{verdict['mae_gain_ci_low']:+.5f}, {verdict['mae_gain_ci_high']:+.5f}] "
              f"-> beats_persistence={verdict['beats_persistence']}")


def main() -> int:
    args = _parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.out.exists() and not args.force:
        print(f"{args.out} already exists: the test split has already been used.\n"
              "Re-running (and then adjusting models) would leak it into your decisions. "
              "Use --force only to reproduce the same numbers.")
        return 2

    dataset = pd.read_csv(args.data_dir / "dataset.csv", index_col="date", parse_dates=True)
    scaler = FeatureScaler.from_dict(
        json.loads((args.data_dir / "scaler.json").read_text(encoding="utf-8"))
    )
    windowed = build_windows(dataset, scaler)
    train, test = windowed.splits["train"], windowed.splits["test"]
    models = load_models(args.models_dir)

    result = evaluate_exported_models(models, train, test)
    n_dates = int(test.meta["date"].nunique())
    _print_summary(result, len(test), n_dates)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "forced_rerun": bool(args.force),
        "split": "test",
        "n_samples": len(test),
        "n_dates": n_dates,
        "models_manifest": {
            k: models.manifest[k] for k in ("exported_at", "data_generated_at", "files")
        },
        "sentiment": "not evaluable: ~30 days of headlines, no history to score against",
        "results": result,
    }
    args.out.write_text(json.dumps(_clean(report), indent=2), encoding="utf-8")
    print(f"\nsaved {args.out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
