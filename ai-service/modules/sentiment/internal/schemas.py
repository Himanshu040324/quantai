from dataclasses import dataclass
from datetime import datetime, timezone

from pydantic import BaseModel, computed_field

from modules.sentiment.internal.constants import STALE_AFTER_DAYS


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

    @computed_field  # derived at read time, never stored (it would go out of date)
    @property
    def age_days(self) -> float:
        as_of = self.as_of if self.as_of.tzinfo else self.as_of.replace(tzinfo=timezone.utc)
        return round(max((datetime.now(timezone.utc) - as_of).total_seconds(), 0.0) / 86400, 2)

    @computed_field
    @property
    def stale(self) -> bool:
        return self.age_days > STALE_AFTER_DAYS


class SentimentUniverseResponse(BaseModel):
    count: int
    results: list[TickerSentiment]


class SentimentHistoryResponse(BaseModel):
    ticker: str
    count: int
    # One snapshot per day, oldest first.
    snapshots: list[TickerSentiment]


class HeadlineScore(BaseModel):
    """One stored headline with FinBERT's verdict, for display."""

    title: str
    link: str
    published_at: datetime
    label: str          # positive | negative | neutral
    score: float        # P(positive) - P(negative), in [-1, 1]


class HeadlinesResponse(BaseModel):
    ticker: str
    model_name: str
    count: int
    headlines: list[HeadlineScore]  # newest first
