"""Inference-only forecasting (Step 4.7). No torch, no Colab, no Mongo.

Loads the exported artifacts (see model_export.py) and turns one ticker's
price history into a 20-day return and volatility forecast.

Honesty gates, read from the manifest written at export time:
- If the meta-model showed no cross-validated skill over the train mean, the
  return forecast IS the train-mean prior (labelled "prior_mean"); the model
  outputs are still returned as components.
- If XGBoost volatility did not beat 20-day persistence, persistence is used.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from modules.forecasting.internal.constants import HORIZON_DAYS, TRADING_DAYS_PER_YEAR
from modules.forecasting.internal.dataset import FeatureScaler
from modules.forecasting.internal.features import FeatureError, build_features
from modules.forecasting.internal.forecast_schemas import (
    ForecastComponents,
    ModelInfo,
    TickerForecast,
)
from modules.forecasting.internal.meta_model import RidgeMeta, build_meta_features
from modules.forecasting.internal.model_export import sha256_file
from modules.forecasting.internal.serving_config import (
    ARTIFACT_FILES,
    FORMAT_VERSION,
    INTERVAL_Z,
    LSTM_CONFIG_FILE,
    LSTM_WEIGHTS_FILE,
    MANIFEST_FILE,
    META_FILE,
    SCALER_FILE,
    STALE_BAR_WARN_DAYS,
    XGB_TREND_FILE,
    XGB_VOL_FILE,
)
from modules.forecasting.internal.training_config import MAX_CALENDAR_GAP_DAYS
from modules.forecasting.internal.xgb_models import (
    predict_trend_proba,
    predict_vol,
    tabular_features,
)

VOL_COLUMN = "vol_20d"


class ForecastError(ValueError):
    """A forecast cannot be produced for the given prices."""


class ModelLoadError(RuntimeError):
    """Artifacts are missing, corrupted or inconsistent."""


# ---------------------------------------------------------------- LSTM (NumPy)

def _sigmoid(a: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-a))


def lstm_forward(x: np.ndarray, w: dict[str, np.ndarray], num_layers: int) -> np.ndarray:
    """(n, T, f) -> (n, 2) z-scored [return, vol]; eval mode (no dropout).

    Matches torch.nn.LSTM: gate order (input, forget, cell, output).
    """
    seq = np.asarray(x, dtype=np.float64)
    for k in range(num_layers):
        w_ih, w_hh, bias = w[f"w_ih_{k}"], w[f"w_hh_{k}"], w[f"b_{k}"]
        hidden = w_hh.shape[1]
        h = np.zeros((seq.shape[0], hidden))
        c = np.zeros_like(h)
        outputs = []
        for t in range(seq.shape[1]):
            gates = seq[:, t, :] @ w_ih.T + h @ w_hh.T + bias
            i, f, g, o = np.split(gates, 4, axis=1)
            c = _sigmoid(f) * c + _sigmoid(i) * np.tanh(g)
            h = _sigmoid(o) * np.tanh(c)
            outputs.append(h)
        seq = np.stack(outputs, axis=1)
    return seq[:, -1, :] @ w["head_w"].T + w["head_b"]


# ------------------------------------------------------------------- bundle

@dataclass(frozen=True, eq=False)
class ForecastModels:
    manifest: dict
    scaler: FeatureScaler
    lstm_weights: dict[str, np.ndarray]
    lstm_config: dict
    trend_model: xgb.XGBClassifier
    vol_model: xgb.XGBRegressor
    meta: RidgeMeta
    prior_mean_return: float
    meta_has_skill: bool
    xgb_vol_beats_persistence: bool
    residual_std: float
    vol_gate_source: str = "validation_split"
    vol_typical_error: float | None = None

    @property
    def lookback(self) -> int:
        return int(self.lstm_config["lookback"])

    def info(self) -> ModelInfo:
        return ModelInfo(
            format_version=self.manifest["format_version"],
            exported_at=self.manifest["exported_at"],
            data_generated_at=self.manifest.get("data_generated_at"),
            meta_has_skill=self.meta_has_skill,
            xgb_vol_beats_persistence=self.xgb_vol_beats_persistence,
            xgb_vol_gate_source=self.vol_gate_source,
            xgb_vol_typical_error=self.vol_typical_error,
            residual_std_20d=self.residual_std,
            prior_mean_return_20d=self.prior_mean_return,
            note=(
                "Return forecasts are close to a random walk. When meta_has_skill is false "
                "the headline return is the historical train-mean prior, not a model output."
            ),
        )


def _vol_typical_error(manifest: dict) -> float | None:
    """Walk-forward MAE of the served XGBoost vol model, only when its gate is open."""
    if not manifest.get("xgb_vol_beats_persistence"):
        return None
    evidence = (manifest.get("xgb_vol_gate") or {}).get("evidence") or {}
    mae = evidence.get("mae_xgboost")
    return float(mae) if mae is not None else None


def load_models(models_dir: Path) -> ForecastModels:
    models_dir = Path(models_dir)
    manifest_path = models_dir / MANIFEST_FILE
    if not manifest_path.exists():
        raise ModelLoadError(
            f"no {MANIFEST_FILE} in {models_dir}; run `python -m scripts.export_models`"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format_version") != FORMAT_VERSION:
        raise ModelLoadError(
            f"artifact format {manifest.get('format_version')} != supported {FORMAT_VERSION}"
        )

    for name in ARTIFACT_FILES:
        path = models_dir / name
        if not path.exists():
            raise ModelLoadError(f"missing artifact {name}")
        if sha256_file(path) != manifest["files"].get(name):
            raise ModelLoadError(f"artifact {name} does not match the manifest hash")

    lstm_config = json.loads((models_dir / LSTM_CONFIG_FILE).read_text(encoding="utf-8"))
    scaler = FeatureScaler.from_dict(
        json.loads((models_dir / SCALER_FILE).read_text(encoding="utf-8"))
    )
    if list(scaler.mean) != list(lstm_config["feature_columns"]):
        raise ModelLoadError("scaler and LSTM feature columns disagree")

    with np.load(models_dir / LSTM_WEIGHTS_FILE) as npz:
        weights = {k: npz[k] for k in npz.files}

    trend = xgb.XGBClassifier()
    trend.load_model(str(models_dir / XGB_TREND_FILE))
    vol = xgb.XGBRegressor()
    vol.load_model(str(models_dir / XGB_VOL_FILE))

    meta_doc = json.loads((models_dir / META_FILE).read_text(encoding="utf-8"))
    return ForecastModels(
        manifest=manifest,
        scaler=scaler,
        lstm_weights=weights,
        lstm_config=lstm_config,
        trend_model=trend,
        vol_model=vol,
        meta=RidgeMeta.from_dict(meta_doc["model"]),
        prior_mean_return=float(manifest["prior_mean_return"]),
        meta_has_skill=bool(manifest["meta_has_skill"]),
        xgb_vol_beats_persistence=bool(manifest["xgb_vol_beats_persistence"]),
        residual_std=float(manifest["residual_std_20d"]),
        vol_gate_source=str((manifest.get("xgb_vol_gate") or {}).get("source", "validation_split")),
        vol_typical_error=_vol_typical_error(manifest),
    )


# ----------------------------------------------------------------- forecast

def make_window(models: ForecastModels, prices: pd.DataFrame) -> tuple[np.ndarray, float, pd.Timestamp]:
    """Latest (1, lookback, f) scaled window, raw vol_20d, and the as-of date."""
    try:
        feats = build_features(prices)
    except FeatureError as exc:
        raise ForecastError(str(exc)) from exc

    lookback = models.lookback
    if len(feats) < lookback:
        raise ForecastError(f"need {lookback} feature rows, have {len(feats)}")
    tail = feats.iloc[-lookback:]
    gaps = np.diff(tail.index.values.astype("datetime64[D]")).astype(int)
    if (gaps > MAX_CALENDAR_GAP_DAYS).any():
        raise ForecastError(
            f"price history has a gap over {MAX_CALENDAR_GAP_DAYS} days inside the last "
            f"{lookback} rows; refusing to stitch across it"
        )
    x = models.scaler.transform(tail).to_numpy(dtype=np.float32)[None, :, :]
    return x, float(tail[VOL_COLUMN].iloc[-1]), tail.index[-1]


def forecast_from_prices(
    models: ForecastModels,
    ticker: str,
    prices: pd.DataFrame,
    today: pd.Timestamp | None = None,
) -> TickerForecast:
    x, persistence_vol, as_of = make_window(models, prices)
    cfg = models.lstm_config

    z = lstm_forward(x, models.lstm_weights, int(cfg["num_layers"]))
    raw = z * np.asarray(cfg["y_std"]) + np.asarray(cfg["y_mean"])
    lstm_return, lstm_vol = float(raw[0, 0]), float(raw[0, 1])

    tab = tabular_features(x)
    trend_proba = float(predict_trend_proba(models.trend_model, tab)[0])
    xgb_vol = float(predict_vol(models.vol_model, tab, np.array([persistence_vol]))[0])
    meta_return = float(
        models.meta.predict(build_meta_features(np.array([lstm_return]), np.array([trend_proba])))[0]
    )

    warnings: list[str] = []
    if models.meta_has_skill:
        expected, return_source = meta_return, "meta_model"
        return_reason = "meta_model_has_cv_skill"
    else:
        expected, return_source = models.prior_mean_return, "prior_mean"
        return_reason = "no_demonstrated_skill_prior_mean"
        warnings.append(
            "Meta-model showed no cross-validated skill over the historical mean; "
            "expected return is the train-mean prior."
        )
    if models.xgb_vol_beats_persistence:
        vol, vol_source, vol_error = xgb_vol, "xgboost", models.vol_typical_error
    else:
        vol, vol_source, vol_error = persistence_vol, "persistence", None

    now = today if today is not None else pd.Timestamp.now().normalize()
    age_days = (now - as_of).days
    if age_days > STALE_BAR_WARN_DAYS:
        warnings.append(f"newest price bar is {age_days} days old")

    half_width = INTERVAL_Z * models.residual_std
    return TickerForecast(
        ticker=ticker,
        as_of=as_of.date(),
        horizon_days=HORIZON_DAYS,
        expected_return_20d=expected,
        expected_return_annualised=expected * TRADING_DAYS_PER_YEAR / HORIZON_DAYS,
        return_interval_95=(expected - half_width, expected + half_width),
        return_source=return_source,
        return_reason=return_reason,
        volatility_annualised=vol,
        volatility_source=vol_source,
        volatility_typical_error=vol_error,
        components=ForecastComponents(
            lstm_return=lstm_return,
            lstm_vol=lstm_vol,
            xgb_trend_proba=trend_proba,
            meta_return=meta_return,
            xgb_vol=xgb_vol,
            persistence_vol=persistence_vol,
        ),
        warnings=warnings,
    )
