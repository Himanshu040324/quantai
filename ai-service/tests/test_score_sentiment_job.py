"""9.5: the scheduled scoring job's run report and pass/fail rule (no FinBERT, no MongoDB)."""
from types import SimpleNamespace

from scripts.score_sentiment import MAX_REFRESH_FAILURE_SHARE, run_scoring


def _sentiment(ticker, score=0.1):
    return SimpleNamespace(ticker=ticker, score=score, raw_mean=score, n_headlines=12, n_positive=5,
                           n_negative=3, n_neutral=4, low_sample=False)


async def _ok_refresh(db, ticker):
    return None


async def _ok_score(db, ticker, scorer):
    return _sentiment(ticker)


async def test_all_tickers_scored_is_ok_and_reported():
    r = await run_scoring(None, ["spy", "TCS.NS"], scorer=None, refresh_news=True,
                          refresh_fn=_ok_refresh, score_fn=_ok_score)
    assert r.ok
    assert [row["ticker"] for row in r.rows] == ["SPY", "TCS.NS"]
    md = r.markdown()
    assert "succeeded" in md and "| SPY | +0.100 | 12 |" in md
    assert r.to_dict()["ok"] is True


async def test_one_scoring_failure_fails_the_run_but_scores_the_rest():
    async def score(db, ticker, scorer):
        if ticker == "GLD":
            raise RuntimeError("model crashed")
        return _sentiment(ticker)

    r = await run_scoring(None, ["SPY", "GLD", "TLT"], None, False, refresh_fn=_ok_refresh, score_fn=score)
    assert not r.ok
    assert [row["ticker"] for row in r.rows] == ["SPY", "TLT"]
    assert r.scoring_failures == {"GLD": "RuntimeError: model crashed"}
    assert "FAILED" in r.markdown() and "scoring failed: RuntimeError" in r.markdown()


async def test_a_few_feed_failures_are_tolerated_but_a_feed_outage_is_not():
    tickers = [f"T{i}" for i in range(10)]

    def refresh_failing(n_bad):
        async def refresh(db, ticker):
            if int(ticker[1:]) < n_bad:
                raise TimeoutError("feed down")
        return refresh

    few = await run_scoring(None, tickers, None, True, refresh_fn=refresh_failing(2), score_fn=_ok_score)
    assert few.ok and len(few.refresh_failures) == 2 and len(few.rows) == 10

    n_bad = int(MAX_REFRESH_FAILURE_SHARE * len(tickers)) + 1
    outage = await run_scoring(None, tickers, None, True, refresh_fn=refresh_failing(n_bad), score_fn=_ok_score)
    assert not outage.ok and len(outage.rows) == 10  # stale cache still scored, but the run is flagged


async def test_nothing_scored_is_a_failure():
    r = await run_scoring(None, [], None, False, refresh_fn=_ok_refresh, score_fn=_ok_score)
    assert not r.ok


async def test_refresh_is_skipped_when_not_requested():
    calls = []

    async def refresh(db, ticker):
        calls.append(ticker)

    await run_scoring(None, ["SPY"], None, False, refresh_fn=refresh, score_fn=_ok_score)
    assert calls == []
