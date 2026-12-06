"""Inference helpers for the trained base models (LSTM, XGBoost).

Shared by the meta-model training script (4.6) and the inference module
(4.7). torch is imported lazily inside `lstm_predict`, so XGBoost-only callers
never need it.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import xgboost as xgb

from modules.forecasting.internal.xgb_models import predict_trend_proba, tabular_features


def lstm_predict(x: np.ndarray, checkpoint_path: Path) -> np.ndarray:
    """(n, lookback, f) scaled windows -> (n, 2) raw [fwd_return, fwd_vol]."""
    import torch

    from modules.forecasting.internal.lstm_model import ReturnVolLSTM

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    cfg = checkpoint["config"]
    if x.shape[1:] != (cfg["lookback"], cfg["n_features"]):
        raise ValueError(
            f"windows {x.shape[1:]} do not match checkpoint "
            f"({cfg['lookback']}, {cfg['n_features']})"
        )
    model = ReturnVolLSTM(
        cfg["n_features"], cfg["hidden_size"], cfg["num_layers"], cfg["dropout"]
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    outputs = []
    with torch.no_grad():
        for i in range(0, len(x), 512):
            outputs.append(model(torch.from_numpy(x[i : i + 512])).numpy())
    z = np.concatenate(outputs)
    return z * np.asarray(cfg["y_std"]) + np.asarray(cfg["y_mean"])


def xgb_trend_proba(x: np.ndarray, model_path: Path) -> np.ndarray:
    """(n, lookback, f) scaled windows -> P(20-day forward return > 0)."""
    model = xgb.XGBClassifier()
    model.load_model(str(model_path))
    return predict_trend_proba(model, tabular_features(x))
