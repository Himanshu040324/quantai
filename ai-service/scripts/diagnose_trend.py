"""
Read-only diagnosis of the XGBoost trend classifier. VALIDATION ONLY.

It never touches the test split and writes no files. Threshold variants are
printed to understand the model, not to pick a threshold to tune toward.

From ai-service/ (or the unzipped Colab bundle root):
    python -m scripts.diagnose_trend
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from modules.forecasting.internal.dataset import FeatureScaler
from modules.forecasting.internal.metrics import block_bootstrap_mean_ci, spearman_ic
from modules.forecasting.internal.windows import build_windows
from modules.forecasting.internal.xgb_evaluation import auc_score
from modules.forecasting.internal.xgb_models import (
    XgbParams,
    best_iteration,
    fit_trend_classifier,
    predict_trend_proba,
    tabular_features,
)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("training_data"))
    p.add_argument("--seed", type=int, default=XgbParams().seed)
    return p.parse_args()


def _logloss(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(np.asarray(p, dtype=float), 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _cross_sectional_ic(meta_dates, fwd_return, proba) -> tuple[float, float, float, int]:
    """Per-date Spearman IC across tickers, then a block-bootstrap CI of its mean."""
    frame = pd.DataFrame({"date": meta_dates, "r": fwd_return, "p": proba})
    values, dates = [], []
    for date, group in frame.groupby("date"):
        if len(group) < 3:
            continue
        ic = spearman_ic(group["r"].to_numpy(), group["p"].to_numpy())
        if not math.isnan(ic):
            values.append(ic)
            dates.append(date)
    if len(values) < 20:
        return math.nan, math.nan, math.nan, len(values)
    lo, hi = block_bootstrap_mean_ci(np.array(values), np.array(dates))
    return float(np.mean(values)), lo, hi, len(values)


def main() -> int:
    args = _parse_args()
    dataset = pd.read_csv(args.data_dir / "dataset.csv", index_col="date", parse_dates=True)
    scaler = FeatureScaler.from_dict(
        json.loads((args.data_dir / "scaler.json").read_text(encoding="utf-8"))
    )
    windowed = build_windows(dataset, scaler)
    train, val = windowed.splits["train"], windowed.splits["val"]

    x_train, x_val = tabular_features(train.x), tabular_features(val.x)
    model = fit_trend_classifier(
        x_train, train.trend_up, x_val, val.trend_up, XgbParams(seed=args.seed)
    )
    proba = predict_trend_proba(model, x_val)
    y = val.trend_up
    base = float(train.trend_up.mean())

    print("\n--- labels ---")
    print(f"train up-share {base:.3f} | val up-share {float(y.mean()):.3f}")

    print("\n--- validation log-loss vs a constant base-rate predictor ---")
    history = model.evals_result()["validation_0"]["logloss"]
    print(f"iterations run {len(history)}, best iteration {best_iteration(model)}")
    print(f"first {history[0]:.5f} | best {min(history):.5f} | last {history[-1]:.5f}")
    print(f"constant base-rate predictor: {_logloss(np.full(len(y), base), y):.5f}")

    print("\n--- predicted probability distribution (validation) ---")
    q = np.quantile(proba, [0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0])
    print("min/5/25/50/75/95/max: " + " ".join(f"{v:.4f}" for v in q))
    print(f"std {proba.std():.4f} | share above 0.5: {float(np.mean(proba > 0.5)):.3f}")

    print("\n--- ranking skill (threshold-free) ---")
    print(f"AUC {auc_score(y, proba):.3f}  pooled IC {spearman_ic(val.y[:, 0], proba):.3f}")
    ic_mean, lo, hi, n_dates = _cross_sectional_ic(
        val.meta["date"].to_numpy(), val.y[:, 0], proba
    )
    print(f"cross-sectional IC (per date) mean {ic_mean:.3f}, 95% CI [{lo:.3f}, {hi:.3f}], {n_dates} dates")

    print("\n--- accuracy under different cutoffs (diagnostic only) ---")
    for name, thr in (
        ("0.5", 0.5),
        ("train base rate", base),
        ("val median prediction", float(np.median(proba))),
    ):
        acc = float(np.mean((proba > thr) == (y == 1)))
        share = float(np.mean(proba > thr))
        print(f"{name:<24} threshold {thr:.4f}  accuracy {acc:.3f}  predicted-up share {share:.3f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())