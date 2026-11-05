"""
Read-only integrity checks on the exported Phase 4 training dataset.

Run from ai-service/:
    python -m scripts.verify_training_dataset

Exit code 0 = all checks passed, 1 = at least one failed. The INFO block is
not pass/fail; it shows numbers you should read (baseline accuracy, gaps).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from modules.forecasting.internal.constants import EMBARGO_DAYS

DEFAULT_DIR = Path("training_data")
GAP_DAYS_THRESHOLD = 5  # calendar days; longer means rows are missing mid-series


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    args = parser.parse_args()

    data = pd.read_csv(args.dir / "dataset.csv", index_col="date", parse_dates=True)
    scaler = json.loads((args.dir / "scaler.json").read_text(encoding="utf-8"))
    manifest = json.loads((args.dir / "manifest.json").read_text(encoding="utf-8"))

    features = manifest["feature_columns"]
    targets = manifest["target_columns"]
    numeric = [*features, "fwd_return", "fwd_vol"]

    results: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append((name, bool(ok), detail))

    required = {*features, *targets, "ticker", "split"}
    check("all expected columns present", required.issubset(data.columns))
    check(
        "split labels are exactly train/val/test/embargo",
        set(data["split"].unique()) == {"train", "val", "test", "embargo"},
        str(sorted(data["split"].unique())),
    )
    check("no NaN/inf in features or targets", np.isfinite(data[numeric]).all().all())
    check(
        "one row per (date, ticker)",
        not data.reset_index().duplicated(["date", "ticker"]).any(),
    )
    check(
        "trend_up equals (fwd_return > 0)",
        ((data["fwd_return"] > 0).astype(int) == data["trend_up"]).all(),
    )
    check(
        "fwd_vol within a plausible range (0, 3)",
        ((data["fwd_vol"] > 0) & (data["fwd_vol"] < 3)).all(),
        f"min={data['fwd_vol'].min():.3f} max={data['fwd_vol'].max():.3f}",
    )

    for name in ("train", "val", "test"):
        expected = manifest["split_summary"][name]["rows"]
        actual = int((data["split"] == name).sum())
        check(f"{name} row count matches manifest", actual == expected, f"{actual} vs {expected}")

    dates = data.index.unique().sort_values()
    by = {s: data.index[data["split"] == s] for s in ("train", "val", "test", "embargo")}
    t_max, v_min, v_max, s_min = (
        by["train"].max(),
        by["val"].min(),
        by["val"].max(),
        by["test"].min(),
    )
    check("train < val < test in time", t_max < v_min and v_max < s_min)

    gap_tv = dates.get_loc(v_min) - dates.get_loc(t_max)
    gap_vs = dates.get_loc(s_min) - dates.get_loc(v_max)
    check(
        f"embargo gaps exceed {EMBARGO_DAYS} dates",
        gap_tv > EMBARGO_DAYS and gap_vs > EMBARGO_DAYS,
        f"train->val {gap_tv}, val->test {gap_vs}",
    )
    emb = by["embargo"]
    in_gaps = ((emb > t_max) & (emb < v_min)) | ((emb > v_max) & (emb < s_min))
    check("every embargo row lies inside a gap", bool(np.all(in_gaps)))

    train = data[data["split"] == "train"]
    mean_diff = max(abs(train[c].mean() - scaler["mean"][c]) for c in features)
    check("scaler means equal train-row means", mean_diff < 1e-8, f"max diff {mean_diff:.2e}")
    mean_s = pd.Series(scaler["mean"])[features]
    std_s = pd.Series(scaler["std"])[features]
    z = ((train[features] - mean_s) / std_s).clip(-5, 5)
    check(
        "z-scored train features: mean~0, std~1",
        z.mean().abs().max() < 0.05 and z.std(ddof=0).between(0.8, 1.05).all(),
        f"max|mean|={z.mean().abs().max():.3f} std range "
        f"[{z.std(ddof=0).min():.3f}, {z.std(ddof=0).max():.3f}]",
    )

    print("CHECKS")
    for name, ok, detail in results:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))

    print("\nINFO")
    print("  rows per ticker:", data["ticker"].value_counts().sort_index().to_dict())
    for name in ("train", "val", "test"):
        part = data[data["split"] == name]
        up = part["trend_up"].mean()
        print(
            f"  {name}: {len(part)} rows, {part.index.nunique()} dates, "
            f"{part.index.min().date()}..{part.index.max().date()}, "
            f"up-rate {up:.3f}, majority-class baseline {max(up, 1 - up):.3f}"
        )
    gaps = {}
    for ticker, part in data.groupby("ticker"):
        step = part.index.sort_values().to_series().diff().dt.days
        gaps[ticker] = int((step > GAP_DAYS_THRESHOLD).sum())
    print(f"  gaps > {GAP_DAYS_THRESHOLD} calendar days per ticker:", gaps)

    return 0 if all(ok for _, ok, _ in results) else 1


if __name__ == "__main__":
    sys.exit(main())