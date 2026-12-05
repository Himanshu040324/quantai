"""
Train and evaluate the Phase 4 XGBoost models (Step 4.4):
a 20-day trend classifier and a volatility model judged against persistence.

From ai-service/ (or the unzipped Colab bundle root):
    python -m scripts.train_xgb              # validation-only run
    python -m scripts.train_xgb --final      # ALSO evaluates test

Early stopping uses the validation split, so validation numbers are mildly
optimistic. Tune on validation only; use --final once, at the end.
"""
from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from modules.forecasting.internal.dataset import FeatureScaler
from modules.forecasting.internal.windows import VOL_COLUMN, build_windows
from modules.forecasting.internal.xgb_evaluation import evaluate_xgb
from modules.forecasting.internal.xgb_models import (
    XgbParams,
    best_iteration,
    fit_trend_classifier,
    fit_vol_regressor,
    predict_trend_proba,
    predict_vol,
    save_model,
    tabular_feature_names,
    tabular_features,
    top_importances,
    vol_log_ratio,
)

logger = logging.getLogger("quantai.forecasting.train_xgb")


def _parse_args() -> argparse.Namespace:
    defaults = XgbParams()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("training_data"))
    p.add_argument("--out-dir", type=Path, default=Path("models_out_xgb"))
    p.add_argument("--n-estimators", type=int, default=defaults.n_estimators)
    p.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
    p.add_argument("--max-depth", type=int, default=defaults.max_depth)
    p.add_argument("--min-child-weight", type=float, default=defaults.min_child_weight)
    p.add_argument("--early-stopping-rounds", type=int, default=defaults.early_stopping_rounds)
    p.add_argument("--seed", type=int, default=defaults.seed)
    p.add_argument("--final", action="store_true", help="also evaluate the test split")
    return p.parse_args()


def _load(data_dir: Path):
    dataset = pd.read_csv(data_dir / "dataset.csv", index_col="date", parse_dates=True)
    scaler = FeatureScaler.from_dict(
        json.loads((data_dir / "scaler.json").read_text(encoding="utf-8"))
    )
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    return dataset, scaler, manifest


def _clean(obj):
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.floating, float)):
        value = float(obj)
        return None if np.isnan(value) else value
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def _print_report(title: str, r: dict) -> None:
    t = r["trend"]
    m = r["momentum_direction"]
    print(f"\n=== {title}: {r['n_samples']} samples, {r['n_dates']} dates ===")

    print("\n20-day trend classifier (XGBoost)")
    print(
        f"accuracy {t['accuracy']:.3f}  95% CI [{t['acc_ci_low']:.3f}, {t['acc_ci_high']:.3f}]"
        f"   | always-majority {t['majority_accuracy']:.3f}"
        f"   | momentum_20d {m['accuracy']:.3f} [{m['acc_ci_low']:.3f}, {m['acc_ci_high']:.3f}]"
    )
    print(
        f"AUC {t['auc']:.3f}  IC {t['ic']:.3f}  "
        f"Brier {t['brier']:.4f} (base-rate Brier {t['brier_base_rate']:.4f})  "
        f"predicted-up share {t['pred_up_share']:.3f}"
    )

    print("\n20-day annualised volatility forecast")
    print(f"{'model':<16}{'IC':>8}{'MAE':>9}{'RMSE':>9}{'R2 v mean':>11}")
    for name, v in r["vol"].items():
        print(
            f"{name:<16}{v['ic']:>8.3f}{v['mae']:>9.4f}{v['rmse']:>9.4f}"
            f"{v['r2_vs_train_mean']:>11.3f}"
        )
    d = r["vol_vs_persistence"]
    verdict = "BEATS persistence" if d["beats_persistence"] else "does NOT beat persistence"
    print(
        f"xgb vs persistence: R2 {d['r2_vs_persistence']:.3f}, "
        f"MAE gain {d['mae_gain']:.4f} "
        f"95% CI [{d['mae_gain_ci_low']:.4f}, {d['mae_gain_ci_high']:.4f}] -> {verdict}"
    )


def main() -> int:
    args = _parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    dataset, scaler, manifest = _load(args.data_dir)
    windowed = build_windows(dataset, scaler)
    train, val, test = (windowed.splits[s] for s in ("train", "val", "test"))
    print("windows:", {k: len(v) for k, v in windowed.splits.items()})

    names = tabular_feature_names(windowed.feature_columns)
    x_train, x_val, x_test = (tabular_features(s.x) for s in (train, val, test))

    params = XgbParams(
        n_estimators=args.n_estimators,
        learning_rate=args.learning_rate,
        max_depth=args.max_depth,
        min_child_weight=args.min_child_weight,
        early_stopping_rounds=args.early_stopping_rounds,
        seed=args.seed,
    )

    persistence = {
        name: split.meta[VOL_COLUMN].to_numpy(dtype=float)
        for name, split in (("train", train), ("val", val), ("test", test))
    }
    trend_model = fit_trend_classifier(x_train, train.trend_up, x_val, val.trend_up, params)
    vol_model = fit_vol_regressor(
        x_train,
        vol_log_ratio(train.y[:, 1], persistence["train"]),
        x_val,
        vol_log_ratio(val.y[:, 1], persistence["val"]),
        params,
    )
    logger.info(
        "best iteration: trend %d, vol %d", best_iteration(trend_model), best_iteration(vol_model)
    )

    def score(name: str, split, x: np.ndarray) -> dict:
        return evaluate_xgb(
            train,
            split,
            predict_trend_proba(trend_model, x),
            predict_vol(vol_model, x, persistence[name]),
        )

    results = {"val": score("val", val, x_val)}
    _print_report("VALIDATION, XGBoost", results["val"])

    if args.final:
        results["test"] = score("test", test, x_test)
        _print_report("TEST (final, report this)", results["test"])
    else:
        print("\nTest split not evaluated. Pass --final once, when tuning is finished.")

    out_dir: Path = args.out_dir
    save_model(trend_model, out_dir / "xgb_trend.json")
    save_model(vol_model, out_dir / "xgb_vol.json")
    payload = {
        "params": asdict(params),
        "best_iteration": {
            "trend": best_iteration(trend_model),
            "vol": best_iteration(vol_model),
        },
        "tabular_feature_names": names,
        "vol_target": "log(fwd_vol / vol_20d); prediction = vol_20d * exp(output)",
        "data_generated_at": manifest.get("generated_at"),
        "importances": {
            "trend": top_importances(trend_model, names),
            "vol": top_importances(vol_model, names),
        },
        "results": results,
    }
    (out_dir / "metrics_xgb.json").write_text(
        json.dumps(_clean(payload), indent=2), encoding="utf-8"
    )
    logger.info("Saved outputs to %s", out_dir.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())