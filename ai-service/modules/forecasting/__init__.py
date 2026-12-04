"""
Public contract for the forecasting module (Phase 4: ML layer).

Other modules and main.py should import ONLY from here, never from
modules.forecasting.internal.*.

Exposes (lazily, so importing a pure helper such as internal.windows does
not drag in FastAPI/Motor; this keeps the training code portable to Colab):
- `router`: FastAPI router (dataset diagnostics now; /forecast in Step 4.7).
- `build_training_bundle`: cache-backed assembly of the labelled training
  dataset and train-only scaler, used by the export script.
- `TrainingBundle`: the bundle's type.
"""
from __future__ import annotations

from typing import Any

__all__ = ["router", "build_training_bundle", "TrainingBundle"]


def __getattr__(name: str) -> Any:
    if name == "router":
        from modules.forecasting.internal.router import router as value
    elif name == "build_training_bundle":
        from modules.forecasting.internal.service import build_training_bundle as value
    elif name == "TrainingBundle":
        from modules.forecasting.internal.bundle import TrainingBundle as value
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value