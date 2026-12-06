"""
Fixed optimizer constraints, per the Phase 3 plan: budget = 100%,
no short-selling, max 25% single-asset cap. Kept as constants (not
request parameters) to keep request schemas minimal — revisit if a
later phase needs per-request overrides.
"""

MAX_SINGLE_ASSET_WEIGHT = 0.25

# CVaR confidence level — industry-standard 95%. Same rationale as the
# 25% cap: fixed for now, not exposed as a request parameter.
CVAR_CONFIDENCE_LEVEL = 0.95

# --- Black-Litterman (Step 4.8) -------------------------------------------
# Market risk-aversion used to back out equilibrium returns: pi = delta * Sigma * w_mkt.
# 2.5 is the conventional market value; it is deliberately NOT the user's lambda,
# because the equilibrium prior describes the market, not the investor.
BL_MARKET_DELTA = 2.5
# Scales the uncertainty of the equilibrium prior (He & Litterman use 0.01-0.05).
BL_TAU = 0.05
# A sentiment score of +1 (all headlines unambiguously positive) becomes a view of
# +SENTIMENT_VIEW_SCALE standard deviations of annual excess return.
SENTIMENT_VIEW_SCALE = 0.25
# Even a large, unanimous headline sample is weak evidence: confidence is capped here.
SENTIMENT_MAX_CONFIDENCE = 0.5
# Confidence ramps with sample size: c = MAX * n / (n + SENTIMENT_CONFIDENCE_HALF_N).
SENTIMENT_CONFIDENCE_HALF_N = 10
