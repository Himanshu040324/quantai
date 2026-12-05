"""Constants for windowing, evaluation (Step 4.3) and XGBoost models (Step 4.4)."""
from modules.forecasting.internal.constants import HORIZON_DAYS

# Two consecutive rows further apart than this (calendar days) mean rows are
# missing; a lookback window spanning such a gap is skipped, never stitched.
MAX_CALENDAR_GAP_DAYS = 7

BOOTSTRAP_RESAMPLES = 2000
# Targets overlap by HORIZON_DAYS, so resample in blocks of that length.
BOOTSTRAP_BLOCK_DAYS = HORIZON_DAYS

# XGBoost defaults (Step 4.4). Deliberately shallow and heavily regularised:
# ~6k training rows of noisy financial data overfit quickly.
XGB_N_ESTIMATORS = 600
XGB_LEARNING_RATE = 0.03
XGB_MAX_DEPTH = 3
XGB_MIN_CHILD_WEIGHT = 20
XGB_SUBSAMPLE = 0.7
XGB_COLSAMPLE_BYTREE = 0.7
XGB_REG_LAMBDA = 5.0
XGB_EARLY_STOPPING_ROUNDS = 40

# Floor applied before taking logs of volatilities (annualised units).
VOL_FLOOR = 1e-4