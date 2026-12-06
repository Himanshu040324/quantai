"""Request/response models for the explainability module."""
from typing import Literal

from pydantic import BaseModel, Field



class Allocation(BaseModel):
    ticker: str = Field(min_length=1)
    weight: float = Field(ge=0, le=1)


class FactOut(BaseModel):
    id: str
    text: str


class ExplainAllocationRequest(BaseModel):
    ticker: str = Field(min_length=1)
    risk_lambda: float = Field(gt=0)
    years: int = Field(default=5, gt=0)
    question: str | None = Field(default=None, max_length=300)


class ExplainAllocationResponse(BaseModel):
    ticker: str
    explanation: str
    source: Literal["llm", "template"]  # template = deterministic fallback, no LLM text shown
    model: str | None = None
    facts: list[FactOut]
    unmatched_numbers: list[float] = []
    notice: str | None = None


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=600)


class WhatIfRequest(BaseModel):
    message: str = Field(min_length=1, max_length=500)
    history: list[ChatTurn] = Field(default=[], max_length=6)
    # The user's current plan; initial_amount and horizon come from the stored profile.
    allocations: list[Allocation] = Field(min_length=1)
    initial_amount: int = Field(ge=0)
    monthly_contribution: int = Field(default=0, ge=0)
    target_amount: int | None = Field(default=None, gt=0)
    horizon_years: int = Field(ge=1, le=50)
    seed: int = Field(default=42, ge=0)


class WhatIfResponse(BaseModel):
    reply: str
    action: Literal["simulate", "clarify", "unsupported"]
    source: Literal["llm", "template", "system"]  # system = fixed text, no model involved
    applied: dict = {}  # parameters actually used (money in minor units)
    facts: list[FactOut] = []
    unmatched_numbers: list[float] = []

