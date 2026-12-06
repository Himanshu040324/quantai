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
