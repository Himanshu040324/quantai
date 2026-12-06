from dataclasses import dataclass
from datetime import datetime

from pydantic import BaseModel


@dataclass(frozen=True)
class HeadlinePrediction:
    """FinBERT's class probabilities for one headline (sum to ~1)."""

    positive: float
    negative: float
    neutral: float

    @property
    def signed(self) -> float:
        """P(positive) - P(negative), in [-1, 1]. Neutral mass pulls toward 0."""
        return self.positive - self.negative

    @property
    def label(self) -> str:
        best = max(
            (("positive", self.positive), ("negative", self.negative), ("neutral", self.neutral)),
            key=lambda pair: pair[1],
        )
        return best[0]


@dataclass(frozen=True)
class ScoredHeadline:
    """A headline with its prediction, as stored and as fed to aggregation."""

    title: str
    link: str
    published_at: datetime
    prediction: HeadlinePrediction


class TickerSentiment(BaseModel):
    ticker: str
    # None when there are no scored headlines at all (distinct from a true 0.0).
    score: float | None
    raw_mean: float | None        # recency-weighted mean before shrinkage
    n_headlines: int              # after de-duplication
    n_positive: int
    n_negative: int
    n_neutral: int
    dispersion: float | None      # recency-weighted std of headline scores
    low_sample: bool              # n_headlines < MIN_HEADLINES: treat with caution
    window_days: int
    model_name: str
    as_of: datetime


class SentimentUniverseResponse(BaseModel):
    count: int
    results: list[TickerSentiment]
