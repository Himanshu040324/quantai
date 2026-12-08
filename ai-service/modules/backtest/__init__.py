"""
Public contract for the backtest module (Phase 7, MATH).

Other modules and main.py import ONLY from here.

Exposes:
- `router`: POST /backtest, the walk-forward strategy comparison.
- `run_backtest`: the same computation, callable in-process.
- `backtest_from_prices`: the computation on given prices (offline reproduction).
- `BacktestRequest`, `BacktestResponse`: its request and response models.
- `BacktestError`: raised for unusable input or insufficient history.
"""
from modules.backtest.internal.engine import BacktestError
from modules.backtest.internal.router import router
from modules.backtest.internal.schemas import BacktestRequest, BacktestResponse
from modules.backtest.internal.service import backtest_from_prices, run_backtest

__all__ = ["router", "run_backtest", "backtest_from_prices", "BacktestRequest", "BacktestResponse", "BacktestError"]
