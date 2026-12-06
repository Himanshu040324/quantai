"""
Public contract for the forecasting module (Phase 4: ML layer).

Other modules and main.py should import ONLY from here, never from
modules.forecasting.internal.*.

Exposes (lazily, so importing a pure helper such as internal.windows does
not drag in FastAPI/Motor; this keeps the training code portable to Colab):
- `router`: FastAPI router for dataset diagnostics (/forecasting/...).
- `forecast_router`: POST /forecast and GET /forecast/model (Step 4.7).
- `forecast_tickers`, `get_forecast_models`: programmatic access for the
  optimizer (Step 4.8).
- `build_training_bundle`: cache-backed assembly of the labelled training
  dataset and train-only scaler, used by the export script.
- `TrainingBundle`: the bundle's type.
- `walk_forward_volatility`: expanding-window evaluation of the XGBoost volatility model
  against persistence (Phase 7); price frames in, report dict out.
"""
from __future__ import annotations

from typing import Any

__all__ = [
    "router",
    "forecast_router",
    "forecast_tickers",
    "get_forecast_models",
    "build_training_bundle",
    "TrainingBundle",
    "walk_forward_volatility",
]


def __getattr__(name: str) -> Any:
    if name == "router":
        from modules.forecasting.internal.router import router as value
    elif name == "forecast_router":
        from modules.forecasting.internal.forecast_router import router as value
    elif name == "forecast_tickers":
        from modules.forecasting.internal.forecast_service import forecast_tickers as value
    elif name == "get_forecast_models":
        from modules.forecasting.internal.forecast_service import get_models as value
    elif name == "build_training_bundle":
        from modules.forecasting.internal.service import build_training_bundle as value
    elif name == "walk_forward_volatility":
        from modules.forecasting.internal.walk_forward import walk_forward_volatility as value
    elif name == "TrainingBundle":
        from modules.forecasting.internal.bundle import TrainingBundle as value
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value