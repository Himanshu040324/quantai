"""Pydantic request/response models for the simulation module.

All money fields are integers in the smallest currency unit (paise / cents);
probabilities and returns are plain fractions (0.73 == 73%)."""
from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from modules.simulation.internal.constants import (
    DEFAULT_PATHS,
    DEFAULT_SEED,
    WEIGHT_SUM_TOLERANCE,
)

MAX_AMOUNT = 10**13  # 100 billion major units: far beyond any real input, keeps float math exact


class SimAllocation(BaseModel):
    ticker: str = Field(min_length=1)
    weight: float = Field(ge=0, le=1)


class SimulationRequest(BaseModel):
    allocations: list[SimAllocation] = Field(min_length=1)
    initial_amount: int = Field(ge=0, le=MAX_AMOUNT, description="Lump sum today, minor units")
    monthly_contribution: int = Field(default=0, ge=0, le=MAX_AMOUNT, description="Minor units, paid at each month end")
    target_amount: int | None = Field(default=None, gt=0, le=MAX_AMOUNT, description="Goal wealth, minor units")
    horizon_years: int = Field(ge=1, le=50)
    n_paths: int = Field(default=DEFAULT_PATHS, ge=1_000, le=50_000)
    seed: int = Field(default=DEFAULT_SEED, ge=0, le=2**32 - 1)
    years: int = Field(default=5, gt=0, description="Years of price history used to estimate risk")
    include_stress: bool = Field(default=True, description="Replay historical crises (needs price history)")

    @field_validator("allocations")
    @classmethod
    def _unique_tickers(cls, value: list[SimAllocation]) -> list[SimAllocation]:
        tickers = [a.ticker for a in value]
        if len(set(tickers)) != len(tickers):
            raise ValueError("duplicate tickers in allocations")
        return value

    @model_validator(mode="after")
    def _check_weights_and_money(self) -> "SimulationRequest":
        total = sum(a.weight for a in self.allocations)
        if abs(total - 1.0) > WEIGHT_SUM_TOLERANCE:
            raise ValueError(f"allocation weights must sum to 1 (got {total:.4f})")
        if self.initial_amount + self.monthly_contribution * self.horizon_years * 12 <= 0:
            raise ValueError("nothing to simulate: initial amount and monthly contribution are both 0")
        return self


class WealthBand(BaseModel):
    month: int
    p5: int
    p25: int
    p50: int
    p75: int
    p95: int


class TerminalSummary(BaseModel):
    mean: int
    p5: int
    p25: int
    p50: int
    p75: int
    p95: int


class AssetAssumption(BaseModel):
    ticker: str
    weight: float
    expected_return: float
    volatility: float


class SimulationAssumptions(BaseModel):
    return_source: Literal["black_litterman_posterior"] = "black_litterman_posterior"
    n_views: int
    portfolio_expected_return: float
    portfolio_volatility: float
    assets: list[AssetAssumption]


class AssetStressImpact(BaseModel):
    ticker: str
    weight: float
    asset_return: float
    contribution: float
    proxy_used: str | None = None  # set when this asset's own history did not reach the window


class StressResult(BaseModel):
    id: str
    name: str
    description: str
    status: Literal["ok", "unavailable"]
    reason: str | None = None
    start_date: date | None = None
    end_date: date | None = None
    portfolio_return: float | None = None
    max_drawdown: float | None = None
    value_before: int | None = None
    value_after: int | None = None
    change: int | None = None
    assets: list[AssetStressImpact] = []


class SimulationResponse(BaseModel):
    horizon_months: int
    n_paths: int
    seed: int
    initial_amount: int
    monthly_contribution: int
    total_contributed: int
    target_amount: int | None
    probability_of_target: float | None
    probability_of_loss: float
    terminal: TerminalSummary
    bands: list[WealthBand]
    assumptions: SimulationAssumptions
    stress_tests: list[StressResult]
    notes: list[str]
