"""
Step 4.5 tests. No torch / network: FinBERT is replaced by a stub scorer,
so these verify everything around the model (label mapping, aggregation,
caching, API) deterministically. A real-model test is marked `model`
and excluded by default.
"""
from datetime import datetime, timedelta, timezone

import pytest

from modules.news import NewsItem
from modules.news.internal import cache_repository as news_repo
from modules.sentiment import score_ticker
from modules.sentiment.internal import cache_repository as sent_repo
from modules.sentiment.internal.aggregation import aggregate, clean_headline, dedup_key
from modules.sentiment.internal.finbert_scorer import rows_to_predictions
from modules.sentiment.internal.schemas import HeadlinePrediction, ScoredHeadline

NOW = datetime(2026, 6, 30, 12, 0, tzinfo=timezone.utc)


def pred(p, n, u=None):
    return HeadlinePrediction(positive=p, negative=n, neutral=1 - p - n if u is None else u)


def scored(title, p, n, days_ago=0.0):
    return ScoredHeadline(
        title=title, link=f"https://x/{title}", published_at=NOW - timedelta(days=days_ago),
        prediction=pred(p, n),
    )


def agg(headlines, **kw):
    return aggregate("AAPL", headlines, model_name="stub", as_of=NOW, **kw)


# ---------- label mapping ----------

def test_rows_to_predictions_uses_model_id2label_not_fixed_order():
    # ProsusAI/finbert order is positive, negative, neutral...
    a = rows_to_predictions([[0.7, 0.2, 0.1]], {0: "positive", 1: "negative", 2: "neutral"})[0]
    assert (a.positive, a.negative, a.neutral) == (0.7, 0.2, 0.1)
    # ...a differently-ordered checkpoint must still map correctly (case-insensitive).
    b = rows_to_predictions([[0.1, 0.7, 0.2]], {0: "Neutral", 1: "Positive", 2: "Negative"})[0]
    assert (b.positive, b.negative, b.neutral) == (0.7, 0.2, 0.1)


def test_rows_to_predictions_rejects_unknown_labels():
    with pytest.raises(ValueError):
        rows_to_predictions([[0.5, 0.5]], {0: "good", 1: "bad"})


def test_prediction_signed_and_label():
    p = pred(0.8, 0.1)
    assert p.signed == pytest.approx(0.7)
    assert p.label == "positive"
    assert pred(0.1, 0.2, 0.7).label == "neutral"
    assert pred(0.05, 0.9).label == "negative"


# ---------- headline cleaning ----------

def test_clean_headline_strips_known_source_suffix():
    assert clean_headline("NVIDIA beats estimates - Reuters", "Reuters") == "NVIDIA beats estimates"


def test_clean_headline_strips_unknown_short_publisher_but_keeps_real_dashes():
    assert clean_headline("TCS wins deal - Economic Times") == "TCS wins deal"
    long_tail = "Profit up - " + "x" * 60
    assert clean_headline(long_tail) == long_tail
    assert clean_headline("No dash here") == "No dash here"


# ---------- aggregation ----------

def test_no_headlines_gives_none_not_zero():
    s = agg([])
    assert s.score is None and s.n_headlines == 0 and s.low_sample is True


def test_all_positive_scores_positive_and_all_negative_negative():
    pos = agg([scored(f"good {i}", 0.9, 0.05) for i in range(10)])
    neg = agg([scored(f"bad {i}", 0.05, 0.9) for i in range(10)])
    assert pos.score > 0.3 and neg.score < -0.3
    assert pos.n_positive == 10 and neg.n_negative == 10


def test_score_is_bounded():
    s = agg([scored(f"h{i}", 1.0, 0.0) for i in range(200)])
    assert -1.0 <= s.score <= 1.0 and s.raw_mean == pytest.approx(1.0)


def test_neutral_headlines_give_near_zero():
    s = agg([scored(f"n{i}", 0.05, 0.05) for i in range(10)])
    assert abs(s.score) < 0.05 and s.n_neutral == 10


def test_shrinkage_pulls_small_samples_toward_zero():
    few = agg([scored(f"a{i}", 0.9, 0.0) for i in range(2)])
    many = agg([scored(f"b{i}", 0.9, 0.0) for i in range(40)])
    assert few.raw_mean == pytest.approx(many.raw_mean)
    assert abs(few.score) < abs(many.score)
    assert few.low_sample is True and many.low_sample is False


def test_recent_headlines_weigh_more_than_old_ones():
    old_pos_new_neg = agg([scored("old good", 0.9, 0.0, 25), scored("new bad", 0.0, 0.9, 0.5)])
    new_pos_old_neg = agg([scored("old bad", 0.0, 0.9, 25), scored("new good", 0.9, 0.0, 0.5)])
    assert old_pos_new_neg.raw_mean < 0 < new_pos_old_neg.raw_mean


def test_headlines_outside_window_are_ignored():
    s = agg([scored("ancient", 0.9, 0.0, 45), scored("recent", 0.0, 0.9, 1)])
    assert s.n_headlines == 1 and s.raw_mean < 0


def test_syndicated_duplicates_counted_once():
    dupes = [
        ScoredHeadline("Apple Hits Record!", f"https://a/{i}", NOW, pred(0.9, 0.0)) for i in range(5)
    ]
    dupes.append(ScoredHeadline("apple hits record", "https://b", NOW, pred(0.9, 0.0)))
    s = agg(dupes + [scored("Other bad news", 0.0, 0.9)])
    assert s.n_headlines == 2
    assert dedup_key("Apple Hits Record!") == dedup_key("apple hits record")


def test_naive_datetimes_are_treated_as_utc():
    naive = ScoredHeadline("n", "l", (NOW - timedelta(days=1)).replace(tzinfo=None), pred(0.9, 0))
    assert agg([naive]).n_headlines == 1


def test_aggregate_is_deterministic():
    hs = [scored(f"h{i}", 0.6, 0.2, i) for i in range(8)]
    assert agg(hs) == agg(list(reversed(hs)))


# ---------- service + persistence (stub model, real Mongo test DB) ----------

class StubScorer:
    model_name = "stub-finbert"

    def __init__(self):
        self.calls: list[list[str]] = []

    def score(self, texts):
        self.calls.append(list(texts))
        # "good" -> positive, "bad" -> negative, otherwise neutral
        return [
            pred(0.9, 0.05) if "good" in t else pred(0.05, 0.9) if "bad" in t else pred(0.05, 0.05)
            for t in texts
        ]


async def seed_news(db, ticker, titles, days_ago=1):
    now = datetime.now(timezone.utc)
    items = [
        NewsItem(
            title=f"{t} - Test Wire", link=f"https://n/{ticker}/{i}",
            published_at=now - timedelta(days=days_ago), source="Test Wire",
        )
        for i, t in enumerate(titles)
    ]
    await news_repo.upsert_items(db, ticker, items)


async def test_score_ticker_scores_and_stores_aggregate(db):
    await seed_news(db, "AAPL", ["good results", "good outlook", "bad lawsuit"])
    scorer = StubScorer()

    s = await score_ticker(db, "AAPL", scorer)

    assert s.n_headlines == 3 and s.n_positive == 2 and s.n_negative == 1
    assert s.score > 0
    # publisher suffix stripped before the model sees the text
    assert all("Test Wire" not in t for t in scorer.calls[0])
    stored = await sent_repo.get_aggregate(db, "AAPL")
    assert stored.score == s.score


async def test_already_scored_headlines_are_not_rescored(db):
    await seed_news(db, "AAPL", ["good one", "bad one"])
    scorer = StubScorer()
    first = await score_ticker(db, "AAPL", scorer)
    second = await score_ticker(db, "AAPL", scorer)

    assert len(scorer.calls) == 1            # second run had nothing new to score
    assert second.score == first.score

    await seed_news(db, "AAPL", ["good one", "bad one", "good new"])  # one new link
    await score_ticker(db, "AAPL", scorer)
    assert len(scorer.calls) == 2 and len(scorer.calls[1]) == 1


async def test_ticker_without_news_stores_none_score(db):
    s = await score_ticker(db, "MSFT", StubScorer())
    assert s.score is None and s.n_headlines == 0
    assert (await sent_repo.get_aggregate(db, "MSFT")).score is None


async def test_aged_out_headlines_are_ignored(db):
    await seed_news(db, "NVDA", ["good old"], days_ago=40)   # outside news retention window
    s = await score_ticker(db, "NVDA", StubScorer())
    assert s.n_headlines == 0


async def test_scorer_returning_wrong_count_raises(db):
    class Broken:
        model_name = "broken"

        def score(self, texts):
            return []

    await seed_news(db, "AAPL", ["good one"])
    with pytest.raises(RuntimeError):
        await score_ticker(db, "AAPL", Broken())


# ---------- API ----------

async def test_api_404_before_scoring_then_200_after(client, db):
    assert (await client.get("/sentiment/AAPL")).status_code == 404

    await seed_news(db, "AAPL", ["good a", "good b", "bad c", "good d", "good e"])
    await score_ticker(db, "AAPL", StubScorer())

    res = await client.get("/sentiment/aapl")
    assert res.status_code == 200
    body = res.json()
    assert body["ticker"] == "AAPL" and body["n_headlines"] == 5
    assert body["score"] > 0 and body["low_sample"] is False


async def test_api_unknown_ticker_400(client, db):
    assert (await client.get("/sentiment/NOPE")).status_code == 400


async def test_api_lists_all_scored(client, db):
    await seed_news(db, "AAPL", ["good a"])
    await seed_news(db, "TCS.NS", ["bad b"])
    scorer = StubScorer()
    await score_ticker(db, "AAPL", scorer)
    await score_ticker(db, "TCS.NS", scorer)

    body = (await client.get("/sentiment")).json()
    assert body["count"] == 2
    assert [r["ticker"] for r in body["results"]] == ["AAPL", "TCS.NS"]


async def test_api_health(client):
    res = await client.get("/sentiment/health")
    assert res.status_code == 200 and res.json()["module"] == "sentiment"


# ---------- real model (opt-in: pytest -m model) ----------

@pytest.mark.model
def test_real_finbert_separates_obvious_headlines():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from modules.sentiment import FinBertScorer

    good, bad = FinBertScorer().score(
        ["Company reports record profit and raises full-year guidance",
         "Company posts huge loss, cuts guidance and faces fraud probe"]
    )
    assert good.label == "positive" and bad.label == "negative"
    assert good.signed > 0.5 > -0.5 > bad.signed
    assert sum((good.positive, good.negative, good.neutral)) == pytest.approx(1.0, abs=1e-3)


# ---------- Step 8.2: staleness + dated history ----------

def make_sentiment(as_of, ticker="AAPL"):
    from modules.sentiment.internal.schemas import TickerSentiment

    return TickerSentiment(
        ticker=ticker, score=0.2, raw_mean=0.2, n_headlines=10, n_positive=5, n_negative=2,
        n_neutral=3, dispersion=0.1, low_sample=False, window_days=30, model_name="stub",
        as_of=as_of,
    )


def test_fresh_aggregate_is_not_stale_old_one_is():
    now = datetime.now(timezone.utc)
    assert make_sentiment(now - timedelta(hours=5)).stale is False
    old = make_sentiment(now - timedelta(days=5))
    assert old.stale is True and 4.9 < old.age_days < 5.1


def test_naive_as_of_from_mongo_is_treated_as_utc():
    naive = (datetime.now(timezone.utc) - timedelta(days=1)).replace(tzinfo=None)
    assert 0.9 < make_sentiment(naive).age_days < 1.1


async def test_staleness_is_never_persisted_so_it_cannot_go_out_of_date(db):
    await sent_repo.save_aggregate(db, make_sentiment(datetime.now(timezone.utc)))
    raw = await db[sent_repo.AGGREGATE_COLLECTION].find_one({"ticker": "AAPL"})
    assert "stale" not in raw and "age_days" not in raw


async def test_history_keeps_one_snapshot_per_day_and_overwrites_same_day(db):
    base = datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc)
    await sent_repo.append_history(db, make_sentiment(base))
    await sent_repo.append_history(db, make_sentiment(base + timedelta(hours=3)))   # same day
    await sent_repo.append_history(db, make_sentiment(base + timedelta(days=1)))
    history = await sent_repo.get_history(db, "AAPL")
    assert len(history) == 2
    assert history[0].as_of < history[1].as_of              # oldest first


async def test_score_ticker_appends_history_and_api_exposes_it(client, db):
    await seed_news(db, "AAPL", ["good a", "bad b"])
    await score_ticker(db, "AAPL", StubScorer())
    body = (await client.get("/sentiment/aapl/history")).json()
    assert body["count"] == 1 and body["snapshots"][0]["ticker"] == "AAPL"
    assert body["snapshots"][0]["stale"] is False
    assert (await client.get("/sentiment/NOPE/history")).status_code == 400


# ---------- Step 8.4: scored headlines for display ----------

async def test_headlines_route_returns_labelled_newest_first_and_respects_window(db, client):
    await seed_news(db, "AAPL", ["good news", "bad news", "plain news"], days_ago=1)
    await score_ticker(db, "AAPL", StubScorer())
    body = (await client.get("/sentiment/aapl/headlines")).json()
    assert body["count"] == 3 and body["model_name"] == "stub-finbert"
    by_title = {h["title"]: h for h in body["headlines"]}
    assert by_title["good news"]["label"] == "positive" and by_title["good news"]["score"] > 0.5
    assert by_title["bad news"]["label"] == "negative" and by_title["bad news"]["score"] < -0.5
    assert by_title["plain news"]["label"] == "neutral"
    dates = [h["published_at"] for h in body["headlines"]]
    assert dates == sorted(dates, reverse=True)

    assert (await client.get("/sentiment/aapl/headlines?limit=1")).json()["count"] == 1
    assert (await client.get("/sentiment/aapl/headlines?limit=9999")).status_code == 200  # clamped


async def test_headlines_route_errors(db, client):
    assert (await client.get("/sentiment/NOPE/headlines")).status_code == 400
    assert (await client.get("/sentiment/AAPL/headlines")).status_code == 404   # nothing scored yet
