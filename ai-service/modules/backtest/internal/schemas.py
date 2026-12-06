"""Request/response models for POST /backtest."""
from datetime import date
from typing import Literal

from pydantic import BaseModel, Field


class BacktestRequest(BaseModel):
    risk_lambda: float = Field(default=2.5, gt=0, le=20, description="Risk aversion, from the user's profile")
    lookback_years: int = Field(default=3, ge=1, le=5, description="Estimation window before each rebalance")
    cost_bps: float = Field(default=10.0, ge=0, le=100, description="Transaction cost per unit of turnover, basis points")
    risk_free_rate: float = Field(default=0.0, ge=0, le=0.2, description="Annual risk-free rate for Sharpe/Sortino")


class Metrics(BaseModel):
    total_return: float
    cagr: float
    annual_volatility: float
    sharpe: float | None
    sortino: float | None
    max_drawdown: float
    calmar: float | None
    avg_turnover: float = Field(description="Mean one-way turnover per monthly rebalance, excluding the initial purchase")
    total_cost_drag: float = Field(description="Sum of per-rebalance cost fractions (an upper bound on wealth lost to costs)")


class CurvePoint(BaseModel):
    date: date
    value: float = Field(description="Wealth indexed to 100 at the start of the test")
    drawdown: float = Field(description="Drawdown from the running peak at this date (<= 0)")


class StrategyResult(BaseModel):
    id: str
    name: str
    description: str
    is_recommended: bool = False
    is_benchmark: bool = False
    metrics: Metrics
    yearly_returns: dict[int, float]
    curve: list[CurvePoint]


class Comparison(BaseModel):
    """Recommended strategy minus another, with a paired block-bootstrap 95% interval."""
    versus_id: str
    versus_name: str
    sharpe_difference: float
    sharpe_ci_low: float
    sharpe_ci_high: float
    annual_return_difference: float
    annual_return_ci_low: float
    annual_return_ci_high: float
    verdict: Literal["better", "worse", "indistinguishable"]
    summary: str


class BacktestResponse(BaseModel):
    start_date: date
    end_date: date
    n_rebalances: int
    n_days: int
    risk_lambda: float
    lookback_years: int
    cost_bps: float
    risk_free_rate: float
    tickers: list[str]
    strategies: list[StrategyResult]
    comparisons: list[Comparison]
    notes: list[str]
