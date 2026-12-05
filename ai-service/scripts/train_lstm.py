"""
Train and evaluate the Phase 4 LSTM (20-day return and volatility).

From ai-service/ (or the unzipped Colab bundle root):
    python -m scripts.train_lstm --baselines-only      # no torch needed
    python -m scripts.train_lstm --epochs 2             # smoke run
    python -m scripts.train_lstm --epochs 60            # validation-only run
    python -m scripts.train_lstm --epochs 60 --final    # ALSO evaluates test

Tune on validation only. Use --final once, at the end; every extra test
evaluation while tuning leaks the test set into your decisions.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import random
from pathlib import Path

import numpy as np
import pandas as pd

from modules.forecasting.internal.dataset import FeatureScaler
from modules.forecasting.internal.evaluation import evaluate_split
from modules.forecasting.internal.windows import WindowedSplit, build_windows

logger = logging.getLogger("quantai.forecasting.train")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("training_data"))
    p.add_argument("--out-dir", type=Path, default=Path("models_out_lstm"))
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--hidden", type=int, default=32)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--baselines-only", action="store_true")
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
    if isinstance(obj, (np.floating, float)):
        value = float(obj)
        return None if np.isnan(value) else value
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def _print_report(title: str, result: dict) -> None:
    print(f"\n=== {title}: {result['n_samples']} samples, {result['n_dates']} dates ===")
    print(
        "always-predict-train-majority direction accuracy: "
        f"{result['majority_direction_accuracy']:.3f}"
    )
    print("\n20-day return forecast")
    print(f"{'model':<16}{'dir_acc':>8}{'95% CI':>18}{'IC':>8}{'MAE':>9}{'RMSE':>9}{'R2 v mean':>11}")
    for name, m in result["return"].items():
        ci = "[{:.3f}, {:.3f}]".format(m["dir_ci_low"], m["dir_ci_high"])
        print(
            f"{name:<16}{m['directional_accuracy']:>8.3f}{ci:>18}{m['ic']:>8.3f}"
            f"{m['mae']:>9.4f}{m['rmse']:>9.4f}{m['r2_vs_train_mean']:>11.3f}"
        )
    print("\n20-day annualised volatility forecast")
    print(f"{'model':<16}{'IC':>8}{'MAE':>9}{'RMSE':>9}{'R2 v mean':>11}")
    for name, m in result["vol"].items():
        print(
            f"{name:<16}{m['ic']:>8.3f}{m['mae']:>9.4f}{m['rmse']:>9.4f}"
            f"{m['r2_vs_train_mean']:>11.3f}"
        )


def _fit_lstm(train: WindowedSplit, val: WindowedSplit, y_mean, y_std, args):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    from modules.forecasting.internal.lstm_model import ReturnVolLSTM

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Training on %s", device)

    train_yz = ((train.y - y_mean) / y_std).astype(np.float32)
    val_yz = ((val.y - y_mean) / y_std).astype(np.float32)

    model = ReturnVolLSTM(train.x.shape[2], args.hidden, args.layers, args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.SmoothL1Loss()

    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(train.x), torch.from_numpy(train_yz)),
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
    )

    def predict_z(x: np.ndarray) -> np.ndarray:
        model.eval()
        outputs = []
        with torch.no_grad():
            for i in range(0, len(x), 512):
                batch = torch.from_numpy(x[i : i + 512]).to(device)
                outputs.append(model(batch).cpu().numpy())
        return np.concatenate(outputs)

    history: list[dict[str, float]] = []
    best_val, best_epoch, best_state, bad_epochs = float("inf"), 0, None, 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * len(xb)
        train_loss = total / len(train)
        val_loss = float(loss_fn(torch.from_numpy(predict_z(val.x)), torch.from_numpy(val_yz)))
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        logger.info("epoch %3d  train %.4f  val %.4f", epoch, train_loss, val_loss)

        if val_loss < best_val - 1e-6:
            best_val, best_epoch, bad_epochs = val_loss, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                logger.info("Early stop at epoch %d (best %d)", epoch, best_epoch)
                break

    model.load_state_dict(best_state)
    return predict_z, best_state, history, best_epoch


def _save_outputs(out_dir, state, config, history, results, windows_info) -> None:
    import torch

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": state, "config": config}, out_dir / "lstm.pt")
    (out_dir / "metrics.json").write_text(
        json.dumps(_clean({"config": config, "windows": windows_info, "results": results}), indent=2),
        encoding="utf-8",
    )
    with (out_dir / "loss_curves.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["epoch", "train_loss", "val_loss"])
        writer.writeheader()
        writer.writerows(history)
    try:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        ax.plot([h["epoch"] for h in history], [h["train_loss"] for h in history], label="train")
        ax.plot([h["epoch"] for h in history], [h["val_loss"] for h in history], label="val")
        ax.set_xlabel("epoch")
        ax.set_ylabel("Huber loss (z-scored targets)")
        ax.legend()
        fig.savefig(out_dir / "loss_curves.png", dpi=120)
        plt.close(fig)
    except ImportError:
        logger.info("matplotlib not installed; skipping loss_curves.png")


def main() -> int:
    args = _parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    random.seed(args.seed)
    np.random.seed(args.seed)

    dataset, scaler, manifest = _load(args.data_dir)
    windowed = build_windows(dataset, scaler)
    train, val, test = (windowed.splits[s] for s in ("train", "val", "test"))

    windows_info = {
        "samples": {name: len(split) for name, split in windowed.splits.items()},
        "skipped_gap_windows": windowed.skipped_gap_windows,
    }
    print("windows:", windows_info)

    baseline_result = evaluate_split(train, val)
    _print_report("VALIDATION, baselines only", baseline_result)
    if args.baselines_only:
        return 0

    y_mean = train.y.mean(axis=0)
    y_std = train.y.std(axis=0)
    predict_z, state, history, best_epoch = _fit_lstm(train, val, y_mean, y_std, args)

    val_result = evaluate_split(train, val, predict_z(val.x) * y_std + y_mean)
    _print_report("VALIDATION, with LSTM", val_result)
    results = {"val": val_result}

    if args.final:
        test_result = evaluate_split(train, test, predict_z(test.x) * y_std + y_mean)
        _print_report("TEST (final, report this)", test_result)
        results["test"] = test_result
    else:
        print("\nTest split not evaluated. Pass --final once, when tuning is finished.")

    config = {
        "n_features": int(train.x.shape[2]),
        "lookback": int(train.x.shape[1]),
        "hidden_size": args.hidden,
        "num_layers": args.layers,
        "dropout": args.dropout,
        "feature_columns": list(windowed.feature_columns),
        "target_columns": ["fwd_return", "fwd_vol"],
        "y_mean": y_mean.tolist(),
        "y_std": y_std.tolist(),
        "seed": args.seed,
        "best_epoch": best_epoch,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "data_generated_at": manifest.get("generated_at"),
    }
    _save_outputs(args.out_dir, state, config, history, results, windows_info)
    logger.info("Saved outputs to %s", args.out_dir.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())