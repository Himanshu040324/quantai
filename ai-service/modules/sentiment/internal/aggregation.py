"""
Pure aggregation of per-headline FinBERT predictions into one per-stock
score. No I/O, no torch: fully unit-testable.

Method (deliberately simple, every step defensible):
1. Per headline: signed = P(positive) - P(negative), in [-1, 1].
2. Drop duplicate stories (syndicated copies of one headline would
   otherwise be counted several times).
3. Recency-weighted mean with exponential decay (half-life HALF_LIFE_DAYS).
4. Shrink toward 0 by n / (n + K): three glowing headlines are weaker
   evidence than thirty. This is a prior, not a fitted parameter.
"""
from __future__ import annotations

import math
import re
from datetime import datetime, timezone

from modules.sentiment.internal.constants import (
    HALF_LIFE_DAYS,
    MIN_HEADLINES,
    SHRINKAGE_K,
    WINDOW_DAYS,
)
from modules.sentiment.internal.schemas import ScoredHeadline, TickerSentiment

_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def clean_headline(title: str, source: str | None = None) -> str:
    """
    Google News titles end with ' - Publisher'. The publisher name is noise
    (and a bias risk) for a sentiment model, so strip it when we can.
    """
    text = " ".join(title.split())
    if source:
        suffix = f" - {source.strip()}"
        if text.endswith(suffix):
            return text[: -len(suffix)].rstrip()
    # Fallback: strip a short trailing ' - Something' segment.
    head, sep, tail = text.rpartition(" - ")
    if sep and head and len(tail) <= 40:
        return head.rstrip()
    return text


def dedup_key(text: str) -> str:
    return _NON_ALNUM.sub(" ", text.lower()).strip()


def _as_utc(dt: datetime) -> datetime:
    # Mongo (Motor default) hands back naive datetimes that are really UTC.
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def aggregate(
    ticker: str,
    headlines: list[ScoredHeadline],
    *,
    model_name: str,
    as_of: datetime | None = None,
    window_days: int = WINDOW_DAYS,
    half_life_days: float = HALF_LIFE_DAYS,
    shrinkage_k: float = SHRINKAGE_K,
    min_headlines: int = MIN_HEADLINES,
) -> TickerSentiment:
    now = _as_utc(as_of) if as_of else datetime.now(timezone.utc)

    # Keep headlines inside the window (never in the future), de-duplicate by
    # normalised text keeping the newest copy.
    unique: dict[str, ScoredHeadline] = {}
    for h in sorted(headlines, key=lambda x: _as_utc(x.published_at), reverse=True):
        age_days = (now - _as_utc(h.published_at)).total_seconds() / 86400.0
        if age_days > window_days:
            continue
        unique.setdefault(dedup_key(h.title), h)
    kept = list(unique.values())
    n = len(kept)

    if n == 0:
        return TickerSentiment(
            ticker=ticker, score=None, raw_mean=None, n_headlines=0,
            n_positive=0, n_negative=0, n_neutral=0, dispersion=None,
            low_sample=True, window_days=window_days, model_name=model_name, as_of=now,
        )

    values: list[float] = []
    weights: list[float] = []
    for h in kept:
        age_days = max((now - _as_utc(h.published_at)).total_seconds() / 86400.0, 0.0)
        weights.append(0.5 ** (age_days / half_life_days))
        values.append(h.prediction.signed)

    w_sum = sum(weights)
    mean = sum(w * v for w, v in zip(weights, values)) / w_sum
    var = sum(w * (v - mean) ** 2 for w, v in zip(weights, values)) / w_sum
    score = mean * n / (n + shrinkage_k)

    labels = [h.prediction.label for h in kept]
    return TickerSentiment(
        ticker=ticker,
        score=round(score, 6),
        raw_mean=round(mean, 6),
        n_headlines=n,
        n_positive=labels.count("positive"),
        n_negative=labels.count("negative"),
        n_neutral=labels.count("neutral"),
        dispersion=round(math.sqrt(var), 6),
        low_sample=n < min_headlines,
        window_days=window_days,
        model_name=model_name,
        as_of=now,
    )
