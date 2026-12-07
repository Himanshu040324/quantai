"""Fixed backtest parameters. Defaults are stated in the response so nothing is hidden."""
from datetime import date

TRADING_DAYS_PER_YEAR = 252

# Price history is pulled from here. Every asset in the universe has data from January 2005, so with the
# default 3-year estimation window the first out-of-sample month is early 2008 and the test spans the
# 2008 crisis, 2015-16, 2018, COVID-19 and the 2022 rate shock.
HISTORY_START = date(2005, 1, 1)

# Calendar days an asset's (forward-filled) price may be carried across a market holiday.
MAX_FFILL_DAYS = 5

# Paired moving-block bootstrap over daily returns (blocks keep volatility clustering).
BOOTSTRAP_BLOCK_DAYS = 21
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 42
BOOTSTRAP_CHUNK = 250

# The naive benchmark: the Sensex index, bought once and held. It is a PRICE index, so it omits
# roughly 1% a year of dividends; that understates the benchmark and must be said wherever it is shown.
BENCHMARK_TICKER = "^BSESN"

# Sample covariance needs a minimum number of aligned daily returns.
MIN_WINDOW_RETURNS = 252

# Month-end samples kept for the equity-curve chart.
EQUITY_CURVE_BASE = 100.0
