"""Pydantic response models for forecasting endpoints."""
from __future__ import annotations

from pydantic import BaseModel

from modules.forecasting.internal.bundle import (
    SPLIT_COLUMN,
    SPLIT_EMBARGO,
    TrainingBundle,
)
from modules.forecasting.internal.features import FEATURE_COLUMNS


class SplitSummary(BaseModel):
    rows: int
    dates: int
    start: str
    end: str


class DatasetSummaryResponse(BaseModel):
    years: int
    feature_columns: list[str]
    tickers: list[str]
    rows_by_ticker: dict[str, int]
    splits: dict[str, SplitSummary]
    embargo_rows: int
    excluded: dict[str, str]

    @classmethod
    def from_bundle(cls, bundle: TrainingBundle, years: int) -> "DatasetSummaryResponse":
        data = bundle.dataset
        counts = data["ticker"].value_counts()
        tickers = sorted(counts.index)
        return cls(
            years=years,
            feature_columns=list(FEATURE_COLUMNS),
            tickers=tickers,
            rows_by_ticker={ticker: int(counts[ticker]) for ticker in tickers},
            splits={
                name: SplitSummary(**summary)
                for name, summary in bundle.split_summary.items()
            },
            embargo_rows=int((data[SPLIT_COLUMN] == SPLIT_EMBARGO).sum()),
            excluded=dict(bundle.excluded),
        )