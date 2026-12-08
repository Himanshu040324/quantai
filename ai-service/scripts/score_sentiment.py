"""
Score cached headlines with FinBERT and store per-stock sentiment in Mongo
(Step 4.5). Run offline / from the news refresh job, never at request time.

From ai-service/:
    pip install -r requirements-ml.txt            # torch + transformers (once)
    python -m scripts.score_sentiment             # score whatever news is cached
    python -m scripts.score_sentiment --refresh-news
    python -m scripts.score_sentiment --tickers SPY TCS.NS

Already-scored headlines are skipped, so re-running is cheap.

Exit code 1 if any ticker fails to score, if more than half of the news feeds fail to refresh,
or if nothing was scored, so a scheduled run (.github/workflows/sentiment.yml) reports failure.
Inside GitHub Actions the per-ticker table is also written to the job summary.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

from modules.news import NEWS_UNIVERSE, get_news_cached
from modules.sentiment import FinBertScorer, score_ticker
from shared.db.connection import close_mongo_connection, connect_to_mongo, get_database

logger = logging.getLogger("quantai.sentiment.script")

# More than this share of news feeds failing means the run did not really refresh anything.
MAX_REFRESH_FAILURE_SHARE = 0.5


@dataclass
class ScoringReport:
    started_at: str
    finished_at: str = ""
    rows: list[dict[str, Any]] = field(default_factory=list)
    refresh_failures: dict[str, str] = field(default_factory=dict)
    scoring_failures: dict[str, str] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        n = len(self.rows) + len(self.scoring_failures)
        too_many_feeds_down = n > 0 and len(self.refresh_failures) > MAX_REFRESH_FAILURE_SHARE * n
        return not self.scoring_failures and not too_many_feeds_down and bool(self.rows)

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "ok": self.ok}

    def markdown(self) -> str:
        lines = [f"### Sentiment scoring {'succeeded' if self.ok else 'FAILED'}", "",
                 f"{self.started_at} to {self.finished_at}", "",
                 "| Ticker | Score | Headlines | Note |", "|---|---|---|---|"]
        for r in self.rows:
            score = "n/a" if r["score"] is None else f"{r['score']:+.3f}"
            lines.append(f"| {r['ticker']} | {score} | {r['n_headlines']} | {'low sample' if r['low_sample'] else ''} |")
        for t, err in {**self.refresh_failures, **self.scoring_failures}.items():
            kind = "scoring" if t in self.scoring_failures else "news refresh"
            lines.append(f"| {t} | - | - | {kind} failed: {err[:120]} |")
        return "\n".join(lines) + "\n"


async def run_scoring(
    db,
    tickers: list[str],
    scorer,
    refresh_news: bool,
    *,
    refresh_fn: Callable[..., Awaitable[Any]] = get_news_cached,
    score_fn: Callable[..., Awaitable[Any]] = score_ticker,
) -> ScoringReport:
    """Refresh (optionally) and score every ticker; one failure never stops the others."""
    report = ScoringReport(started_at=datetime.now(timezone.utc).isoformat())
    for ticker in (t.upper() for t in tickers):
        if refresh_news:
            try:
                await refresh_fn(db, ticker)
            except Exception as exc:  # one bad feed must not stop the run
                logger.warning("news refresh failed for %s: %s", ticker, exc)
                report.refresh_failures[ticker] = f"{type(exc).__name__}: {exc}"
        try:
            s = await score_fn(db, ticker, scorer)
        except Exception as exc:
            logger.error("scoring failed for %s: %s", ticker, exc)
            report.scoring_failures[ticker] = f"{type(exc).__name__}: {exc}"
            continue
        report.rows.append({
            "ticker": ticker, "score": s.score, "raw_mean": s.raw_mean, "n_headlines": s.n_headlines,
            "n_positive": s.n_positive, "n_negative": s.n_negative, "n_neutral": s.n_neutral,
            "low_sample": s.low_sample,
        })
    report.finished_at = datetime.now(timezone.utc).isoformat()
    return report


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tickers", nargs="*", default=list(NEWS_UNIVERSE))
    p.add_argument(
        "--refresh-news",
        action="store_true",
        help="refresh headlines via the news module (cache-aware) before scoring",
    )
    p.add_argument("--summary", type=Path, default=None, help="also write the run report as JSON here")
    return p.parse_args()


async def _run(tickers: list[str], refresh_news: bool, summary: Optional[Path]) -> int:
    from modules.sentiment import ensure_indexes

    await connect_to_mongo()
    try:
        db = get_database()
        await ensure_indexes(db)
        report = await run_scoring(db, tickers, FinBertScorer(), refresh_news)
    finally:
        await close_mongo_connection()

    print(f"{'ticker':<14}{'score':>8}{'raw':>8}{'n':>5}{'pos':>5}{'neg':>5}{'neu':>5}  note")
    for r in report.rows:
        score = "n/a" if r["score"] is None else f"{r['score']:+.3f}"
        raw = "n/a" if r["raw_mean"] is None else f"{r['raw_mean']:+.3f}"
        note = "LOW SAMPLE" if r["low_sample"] else ""
        print(f"{r['ticker']:<14}{score:>8}{raw:>8}{r['n_headlines']:>5}"
              f"{r['n_positive']:>5}{r['n_negative']:>5}{r['n_neutral']:>5}  {note}")
    for t, err in report.refresh_failures.items():
        print(f"news refresh FAILED for {t}: {err}")
    for t, err in report.scoring_failures.items():
        print(f"scoring FAILED for {t}: {err}")

    if summary is not None:
        summary.parent.mkdir(parents=True, exist_ok=True)
        summary.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    step_summary = os.environ.get("GITHUB_STEP_SUMMARY")  # set inside GitHub Actions
    if step_summary:
        with open(step_summary, "a", encoding="utf-8") as fh:
            fh.write(report.markdown())
    print("OK" if report.ok else "FAILED: see the failures above")
    return 0 if report.ok else 1


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = _parse_args()
    sys.exit(asyncio.run(_run(args.tickers, args.refresh_news, args.summary)))


if __name__ == "__main__":
    main()
