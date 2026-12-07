"""
Export trained models to the inference artifact folder (Step 4.7).

Reads the outputs of Steps 4.3 / 4.4 / 4.6 and writes <repo>/models/ with:
  lstm.npz + lstm_config.json   LSTM as plain arrays (no torch at runtime)
  xgb_trend.json, xgb_vol.json  XGBoost models
  meta.json, scaler.json        meta-model and feature scaler
  manifest.json                 SHA-256 hashes + the honesty gates

From ai-service/ (needs torch once, to read lstm.pt; the service does not):
    python -m scripts.export_models
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from modules.forecasting.internal.model_export import (
    ExportError,
    convert_lstm_state,
    decide_vol_gate,
    write_artifacts,
)
from modules.forecasting.internal.serving_config import DEFAULT_MODELS_DIR

logger = logging.getLogger("quantai.forecasting.export")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lstm", type=Path, default=Path("models_out_lstm/lstm.pt"))
    p.add_argument("--xgb-dir", type=Path, default=Path("models_out_xgb"))
    p.add_argument("--meta-dir", type=Path, default=Path("models_out_meta"))
    p.add_argument("--data-dir", type=Path, default=Path("training_data"))
    p.add_argument(
        "--walk-forward-report",
        type=Path,
        default=None,
        help="Opt-in: reports/walk_forward_volatility.json. If it passes the pre-registered "
        "rule, the volatility gate opens; the evidence is recorded in the manifest.",
    )
    p.add_argument(
        "--study-report",
        type=Path,
        default=None,
        help="Opt-in: reports/ml_study.json. Its XGBoost-vs-persistence row decides the volatility "
        "gate under the same rule (re-checked here) and supersedes --walk-forward-report.",
    )
    p.add_argument("--out-dir", type=Path, default=DEFAULT_MODELS_DIR)
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    import torch

    checkpoint = torch.load(args.lstm, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    state = {k: v.numpy() for k, v in checkpoint["state_dict"].items()}
    arrays = convert_lstm_state(state, int(config["num_layers"]))

    meta_doc = json.loads((args.meta_dir / "meta.json").read_text(encoding="utf-8"))
    xgb_doc = json.loads((args.xgb_dir / "metrics_xgb.json").read_text(encoding="utf-8"))

    if meta_doc["has_skill_cv"] is False:
        logger.warning("Meta-model has NO cross-validated skill: the service will serve the prior mean.")
    val_beats = bool(xgb_doc["results"]["val"]["vol_vs_persistence"]["beats_persistence"])
    wf_report = None
    if args.walk_forward_report is not None:
        wf_report = json.loads(args.walk_forward_report.read_text(encoding="utf-8"))
    study = None
    if args.study_report is not None:
        study = json.loads(args.study_report.read_text(encoding="utf-8"))
    try:
        gate = decide_vol_gate(val_beats, wf_report, study)
    except ExportError as exc:
        logger.error("%s", exc)
        return 1
    beats = gate["beats"]
    logger.info("volatility gate: %s (source: %s)", "OPEN" if beats else "closed", gate["source"])
    if not beats:
        logger.warning("XGBoost volatility does not beat persistence: the service will use persistence.")

    summary = {
        "horizon_days": 20,
        "lookback": int(config["lookback"]),
        "feature_columns": list(config["feature_columns"]),
        "prior_mean_return": float(meta_doc["train_mean_return"]),
        "meta_has_skill": bool(meta_doc["has_skill_cv"]),
        "xgb_vol_beats_persistence": beats,
        "xgb_vol_gate": gate,
        # Out-of-sample RMSE of the 20-day return forecast: the interval half-width basis.
        "residual_std_20d": float(meta_doc["results"]["val_cv"]["return"]["meta"]["rmse"]),
    }
    try:
        manifest = write_artifacts(
            args.out_dir,
            arrays,
            config,
            args.xgb_dir / "xgb_trend.json",
            args.xgb_dir / "xgb_vol.json",
            args.meta_dir / "meta.json",
            args.data_dir / "scaler.json",
            summary,
            config.get("data_generated_at"),
        )
    except ExportError as exc:
        logger.error("%s", exc)
        return 1

    print(f"exported to {args.out_dir.resolve()}")
    for name, digest in manifest["files"].items():
        print(f"  {name:<18}{digest[:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
