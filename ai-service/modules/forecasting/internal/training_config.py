"""Constants for windowing and evaluation (Step 4.3)."""
from modules.forecasting.internal.constants import HORIZON_DAYS

# Two consecutive rows further apart than this (calendar days) mean rows are
# missing; a lookback window spanning such a gap is skipped, never stitched.
MAX_CALENDAR_GAP_DAYS = 7

BOOTSTRAP_RESAMPLES = 2000
# Targets overlap by HORIZON_DAYS, so resample in blocks of that length.
BOOTSTRAP_BLOCK_DAYS = HORIZON_DAYS