"""Constants for exported model artifacts and live inference (Step 4.7)."""
from pathlib import Path

FORMAT_VERSION = 1

# <repo>/models, sitting beside ai-service/ (internal -> forecasting -> modules -> ai-service -> repo).
DEFAULT_MODELS_DIR = Path(__file__).resolve().parents[4] / "models"

LSTM_WEIGHTS_FILE = "lstm.npz"
LSTM_CONFIG_FILE = "lstm_config.json"
XGB_TREND_FILE = "xgb_trend.json"
XGB_VOL_FILE = "xgb_vol.json"
META_FILE = "meta.json"
SCALER_FILE = "scaler.json"
MANIFEST_FILE = "manifest.json"
ARTIFACT_FILES = (
    LSTM_WEIGHTS_FILE,
    LSTM_CONFIG_FILE,
    XGB_TREND_FILE,
    XGB_VOL_FILE,
    META_FILE,
    SCALER_FILE,
)

# 95% two-sided normal interval around the 20-day return forecast.
INTERVAL_Z = 1.96
# Warn when the newest bar is older than this many calendar days.
STALE_BAR_WARN_DAYS = 7
