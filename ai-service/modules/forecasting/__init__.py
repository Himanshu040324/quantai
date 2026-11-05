"""
Public contract for the forecasting module (Phase 4: ML layer).

Other modules and main.py should import ONLY from here, never from
modules.forecasting.internal.*.

Exposes:
- `router`: FastAPI router (dataset diagnostics now; /forecast in Step 4.7).
- `build_training_bundle`: cache-backed assembly of the labelled training
  dataset and train-only scaler, used by the export script.
- `TrainingBundle`: the bundle's type.
"""
from modules.forecasting.internal.bundle import TrainingBundle
from modules.forecasting.internal.router import router
from modules.forecasting.internal.service import build_training_bundle

__all__ = ["router", "build_training_bundle", "TrainingBundle"]