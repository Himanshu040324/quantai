"""Packaging of trained models into the inference artifact folder (Step 4.7).

Pure NumPy / stdlib: converts a PyTorch LSTM state_dict (already turned into
plain arrays by the export script) into a torch-free `.npz`, copies the
XGBoost / meta / scaler files and writes a manifest with SHA-256 hashes, so
the service can detect a missing or corrupted artifact at load time.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping

import numpy as np

from modules.forecasting.internal.serving_config import (
    ARTIFACT_FILES,
    FORMAT_VERSION,
    LSTM_CONFIG_FILE,
    LSTM_WEIGHTS_FILE,
    MANIFEST_FILE,
    META_FILE,
    SCALER_FILE,
    XGB_TREND_FILE,
    XGB_VOL_FILE,
)


class ExportError(ValueError):
    """Raised when artifacts cannot be exported safely."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def convert_lstm_state(state: Mapping[str, np.ndarray], num_layers: int) -> dict[str, np.ndarray]:
    """ReturnVolLSTM state_dict (as arrays) -> flat arrays for the NumPy forward pass.

    PyTorch keeps two bias vectors per layer; they only ever appear summed, so
    they are stored pre-summed.
    """
    out: dict[str, np.ndarray] = {}
    try:
        for k in range(num_layers):
            out[f"w_ih_{k}"] = np.asarray(state[f"lstm.weight_ih_l{k}"], dtype=np.float64)
            out[f"w_hh_{k}"] = np.asarray(state[f"lstm.weight_hh_l{k}"], dtype=np.float64)
            out[f"b_{k}"] = np.asarray(
                state[f"lstm.bias_ih_l{k}"], dtype=np.float64
            ) + np.asarray(state[f"lstm.bias_hh_l{k}"], dtype=np.float64)
        out["head_w"] = np.asarray(state["head.1.weight"], dtype=np.float64)
        out["head_b"] = np.asarray(state["head.1.bias"], dtype=np.float64)
    except KeyError as exc:
        raise ExportError(f"checkpoint is missing parameter {exc}") from exc
    return out


def study_vol_evidence(study_report: dict, model: str = "xgboost") -> dict:
    """Pull the XGBoost-vs-persistence row out of reports/ml_study.json and RE-CHECK the rule.

    The study's own verdict flag is not trusted: the 95% interval of the pooled MAE gain must be
    entirely above zero AND the share of folds won must reach MIN_WIN_FRACTION.
    """
    from modules.forecasting.internal.study_compare import MIN_WIN_FRACTION

    try:
        cmp = study_report["volatility"]["comparisons"][model]
        evidence = {
            "report": "reports/ml_study.json",
            "row": f"volatility.comparisons.{model}",
            "n_folds": int(cmp["n_folds"]),
            "n_assets": len(cmp["per_asset"]),
            "first_test_date": study_report["first_test_date"],
            "last_test_date": study_report["last_test_date"],
            "mae_persistence": float(cmp["mean_loss_reference"]),
            "mae_xgboost": float(cmp["mean_loss_candidate"]),
            "mae_gain_ci95": [float(x) for x in cmp["gain_ci95"]],
            "win_fraction": float(cmp["win_fraction"]),
            "min_win_fraction": MIN_WIN_FRACTION,
            "scope": "recipe evidence: the study re-fits the production XGBoost settings in every "
            "fold on all assets; the exported artifact itself was fitted once on its training set",
        }
    except (KeyError, TypeError, IndexError, ValueError) as exc:
        raise ExportError(f"ML study report is malformed: {exc!r}") from exc
    evidence["passes"] = bool(
        evidence["mae_gain_ci95"][0] > 0.0 and evidence["win_fraction"] >= MIN_WIN_FRACTION
    )
    return evidence


def decide_vol_gate(
    val_beats: bool, walk_forward_report: dict | None, study_report: dict | None = None
) -> dict:
    """Decide whether the XGBoost volatility forecast is served (vs persistence).

    Default evidence is the single validation split. A walk-forward report may
    open the gate, but only by passing the pre-registered rule, which is
    RE-CHECKED here from the report's own numbers (its summary flag is not
    trusted): the 95% CI of the pooled MAE gain over persistence must exclude 0
    AND the share of folds won must reach the rule's minimum. Returns the
    decision plus the evidence that justified it, for the manifest.
    """
    if study_report is not None:
        # The 16-asset ML study (docs/ML_Study_Protocol.md) supersedes the older walk-forward report.
        evidence = study_vol_evidence(study_report)
        if evidence["passes"]:
            return {"beats": True, "source": "ml_study", "evidence": evidence}
        return {"beats": bool(val_beats), "source": "validation_split", "evidence": evidence}
    if walk_forward_report is None:
        return {"beats": bool(val_beats), "source": "validation_split", "evidence": None}

    try:
        ci_low = float(walk_forward_report["mae_gain_ci95"][0])
        win_fraction = float(walk_forward_report["win_fraction"])
        min_win = float(walk_forward_report["rule"]["min_win_fraction"])
        evidence = {
            "report": "reports/walk_forward_volatility.json",
            "n_folds": int(walk_forward_report["n_folds"]),
            "mae_persistence": float(walk_forward_report["mae_persistence"]),
            "mae_xgboost": float(walk_forward_report["mae_xgboost"]),
            "mae_gain_ci95": [float(x) for x in walk_forward_report["mae_gain_ci95"]],
            "win_fraction": win_fraction,
            "min_win_fraction": min_win,
        }
    except (KeyError, TypeError, IndexError, ValueError) as exc:
        raise ExportError(f"walk-forward report is malformed: {exc!r}") from exc

    passes = ci_low > 0.0 and win_fraction >= min_win
    if not passes:
        # Never open the gate on a failing report; keep the stricter validation verdict.
        return {"beats": bool(val_beats), "source": "validation_split", "evidence": evidence}
    return {"beats": True, "source": "walk_forward_override", "evidence": evidence}


def write_artifacts(
    out_dir: Path,
    lstm_arrays: Mapping[str, np.ndarray],
    lstm_config: dict,
    xgb_trend_path: Path,
    xgb_vol_path: Path,
    meta_path: Path,
    scaler_path: Path,
    summary: dict,
    data_generated_at: str | None,
) -> dict:
    """Write every artifact plus manifest.json into `out_dir`; returns the manifest."""
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / LSTM_WEIGHTS_FILE, **lstm_arrays)
    (out_dir / LSTM_CONFIG_FILE).write_text(json.dumps(lstm_config, indent=2), encoding="utf-8")
    for source, name in (
        (xgb_trend_path, XGB_TREND_FILE),
        (xgb_vol_path, XGB_VOL_FILE),
        (meta_path, META_FILE),
        (scaler_path, SCALER_FILE),
    ):
        if not source.exists():
            raise ExportError(f"missing input file: {source}")
        shutil.copyfile(source, out_dir / name)

    manifest = {
        "format_version": FORMAT_VERSION,
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "data_generated_at": data_generated_at,
        "files": {name: sha256_file(out_dir / name) for name in ARTIFACT_FILES},
        **summary,
    }
    (out_dir / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
