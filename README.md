# QuantAI

An explainable portfolio-optimization platform for Indian investors:

> **ML forecasts the inputs → Math decides the allocation → Gen AI explains it.**

You sign up with a capital amount, a time horizon and a risk level. QuantAI proposes a long-only allocation across sixteen liquid assets in five classes (Indian and global equities, government bonds, gold), in rupees, shows the probability of reaching your goal, replays the 2008 and COVID crashes against your portfolio, explains *why* each weight is what it is, and lets you ask "what if I invest 20,000 a month?". Every claim the AI makes is computed first by code; the language model only narrates numbers it was given.

This is a learning/portfolio project, not investment advice.

## Architecture

```mermaid
flowchart LR
  U[Browser<br/>React + Vite + Tailwind] -->|JWT| G[Express API gateway<br/>auth, profile, proxy]
  G -->|X-Internal-Key| F[FastAPI ai-service]
  G --- M[(MongoDB Atlas)]
  F --- M
  F -->|prices, news| Y[Yahoo Finance / RSS]
  F -->|narration only| L[Groq LLM]

  subgraph F[FastAPI ai-service]
    direction TB
    MD[market_data] --> OPT
    ML[forecasting + sentiment<br/><b>ML</b>] --> OPT
    OPT[optimization<br/>Black-Litterman + Markowitz / CVaR<br/><b>Math</b>] --> SIM[simulation<br/>Monte Carlo + stress<br/><b>Math</b>]
    OPT --> BT[backtest<br/>walk-forward<br/><b>Math</b>]
    SIM --> EX[explainability<br/>grounded narration<br/><b>Gen AI</b>]
    OPT --> EX
  end
```

Each backend module exposes a public contract through its `__init__` / `index.js`; nothing imports another module's `internal/` files.

### The Math / ML / Gen AI separation

| Layer | What it does | What it is allowed to do |
|---|---|---|
| **Math** (green) | Black-Litterman returns, constrained mean-variance and CVaR optimization (CVXPY), 10,000-path Monte Carlo, historical stress replays, walk-forward backtest | Decide the allocation and every probability shown |
| **ML** (amber) | LSTM + XGBoost forecasters, FinBERT news sentiment | Supply *inputs* (views, volatility). Gated by measured skill: a model that has not beaten its baseline cannot drive the optimizer |
| **Gen AI** (purple) | Writes the "why" and answers what-if questions | Narrate numbered facts it is handed. Every number in a reply is checked against those facts; a reply with an ungrounded number is retried once, then replaced by the plain facts |

## What is trained and what is pre-built

| Component | Status |
|---|---|
| 2-layer LSTM (return/volatility), XGBoost trend + volatility, Ridge meta-model | **Trained here** on 5 years of the original eight tickers (four of which are still in the universe); exported as small arrays and served in NumPy (no PyTorch at runtime). The XGBoost volatility model is used because it beat the persistence baseline in repeated walk-forward tests (95% CI of the error reduction above zero, recorded in `models/manifest.json`). The return forecast showed no skill, so it is shown as a labelled historical average, never as a prediction |
| FinBERT sentiment (`ProsusAI/finbert`) | **Pre-built**, inference only. Run offline; scores are stored in MongoDB. Not deployed (does not fit 512 MB) |
| Language model (Groq `openai/gpt-oss-20b`) | **Pre-built API**, narration and request parsing only |
| Black-Litterman, optimizers, Monte Carlo, backtest | **Mathematics**, nothing is learned |

## Honest results

These are the numbers as measured. None of them is cherry-picked, and several are unflattering on purpose.

**Return forecasting has no demonstrated skill.** On the held-out test split (1,128 samples) the meta-model's direction accuracy is 0.518 [0.405, 0.599], equal to predicting the training mean; its MSE gain is −0.000028 (95% CI [−0.000102, +0.000034]). So the production app serves the historical prior as the return forecast, labelled as such, and the forecaster does not drive the optimizer.

**Volatility is predictable.** Walk-forward over 28 expanding-window folds (2013-2026, 26,915 test samples), XGBoost's volatility error is 16.8% lower than persistence (MAE 0.0685 vs 0.0823; gain +0.0138, 95% CI [+0.0107, +0.0181]; wins 27 of 28 folds). About two thirds of that is plain mean reversion: a two-parameter AR(1) in log-volatility gets 0.0725. XGBoost still beats that baseline (+0.0040, CI [+0.0021, +0.0057], 25 of 28 folds). The decision rule was fixed before running. Report: `ai-service/reports/walk_forward_volatility.json`.

**Universe.** Sixteen assets chosen by a written rule (`ai-service/modules/market_data/internal/universe.py`): broad, liquid instruments with history from before 2008, one slot per asset class (two for the large classes). India equity (Sensex index plus eight large Nifty stocks), US equity (SPY, QQQ), international equity (EFA, EEM), government bonds (TLT, IEF) and gold (GLD). The earlier single US stocks (AAPL, MSFT, NVDA) were removed: they were picked with hindsight. All maths runs in **INR**: US-listed assets are converted with the daily USD/INR rate, so rupee moves count as return and risk.

**Strategy backtest** (walk-forward, monthly rebalance, 3-year estimation window, 10 bps cost, Feb 2008 to Dec 2026, 227 rebalances, so the 2008 crisis is out-of-sample; moderate risk, risk-aversion 2.5):

| Strategy | CAGR | Volatility | Sharpe | Sortino | Max drawdown |
|---|---|---|---|---|---|
| QuantAI allocation | 12.7% | 9.2% | 1.31 | 1.96 | −16.2% |
| Historical-mean Markowitz | 12.9% | 14.0% | 0.91 | 1.30 | −33.4% |
| Equal weight | 14.2% | 13.0% | 1.06 | 1.56 | −34.9% |
| S&P BSE Sensex (price index) | 8.6% | 19.7% | 0.51 | 0.73 | −56.3% |

- The platform beats the Sensex benchmark with statistical confidence (Sharpe difference +0.80, 95% CI [+0.43, +1.19]) and beats historical-mean Markowitz (+0.40, CI [+0.09, +0.70]).
- It does **not** beat equal weight on Sharpe with confidence: the difference is +0.25 with an interval [−0.003, +0.507] that only just includes zero. Equal weight earns a higher CAGR (14.2% vs 12.7%). What the platform delivers is lower risk: volatility 9.2% against 13.0%, and a maximum drawdown of −16% against −35%.
- The risk dial is real but uneven: conservative (risk-aversion 4.0) / moderate (2.5) / aggressive (1.2) give volatility 8.9% / 9.2% / 11.4% and maximum drawdown −15.6% / −16.2% / −25.8%. Conservative and moderate are close because the 25% single-asset cap binds on bonds.
- Part of the diversification benefit is the rupee: bonds and gold are US-listed here, and the rupee depreciated against the dollar over the period. Reporting a local-currency version is part of a later chunk.
- Survivorship bias remains for the eight Indian single stocks (today's large caps that were listed in 2005). The Sensex benchmark is a price index, so it omits about 1% a year of dividends and is understated.
- Sentiment views cannot be backtested (only ~30 days of headlines exist), so the backtested platform allocation is the production allocation *without* sentiment.
- The ML models were trained and tested on the earlier eight-asset universe. Forecasts for assets outside that data are labelled **unvalidated** in the app until retraining (a later chunk).

**Monte Carlo and stress tests** are scenario statements, not predictions: returns are jointly normal (real tails are fatter) and expected returns equal the equilibrium prior plus a stated 6.5% risk-free rate when no views apply. Historical replays are run on the current universe in rupees; every asset has data back to 2005, so no proxies are needed. For example a 30% Sensex / 30% S&P 500 / 20% Treasuries / 20% gold mix lost 4% in the 2008 crisis (equities −41% to −55%, bonds and gold +59% to +64% in rupees) and 17% in the COVID crash.

## Run it locally

Prerequisites: Python 3.12+, Node 20+, a MongoDB Atlas URI, and (for explanations) a free Groq API key.

```bash
# 1. AI service
cd ai-service
cp .env.example .env            # fill MONGODB_URI and GROQ_API_KEY
pip install -r requirements.txt
python -m uvicorn main:app --port 8000 --loop asyncio:SelectorEventLoop
# (Windows only: the flag avoids a Python asyncio bug where one reset connection closes the
#  server's listening socket and every later request fails. On Linux/macOS it is harmless.)

# 2. API gateway
cd backend
cp .env.example .env            # fill MONGODB_URI, JWT_ACCESS_SECRET, JWT_REFRESH_SECRET
npm install
npm run dev

# 3. Frontend
cd frontend
cp .env.example .env
npm install
npm run dev                     # http://localhost:5173
```

The first simulation or backtest downloads about 16 years of prices and takes a minute; later runs read from MongoDB.

## Tests

| Suite | Command | Needs |
|---|---|---|
| AI service (offline, 401 tests) | `cd ai-service && python -m pytest` | MongoDB (uses the `quantai_test` database only) |
| AI service, real Groq | `python -m pytest -m llm` | Groq key; sends synthetic data only |
| Gateway + auth | `cd backend && npm test` | nothing |
| Full user journey on the live stack | `cd backend && E2E=1 npx jest tests/e2e.live.test.js --runInBand` | both servers running, Groq key |
| Frontend | `cd frontend && npm run lint && npm run build` | nothing |

## Deploy

Free-tier deployment (Vercel + Render + Atlas M0 + Groq) is in [docs/Deployment.md](docs/Deployment.md); `render.yaml` and `frontend/vercel.json` are ready.

## Known limitations

- Expected returns are the equilibrium prior plus gentle sentiment views; the ML forecaster does not move them (no measured skill).
- The Black-Litterman prior uses a stated asset-class reference mix (30% India equity, 20% US, 15% international, 25% bonds, 10% gold) because market-cap weights do not exist for ETFs and indices. Its influence is tested in a later chunk. The prior gives excess returns, so a stated risk-free rate of 6.5% a year (roughly the Indian 10-year yield, an assumption set in `optimization/internal/constants.py`) is added to get the expected returns shown and simulated. It shifts every asset equally, so it does not change the allocation or any backtest number. The prior's own level is still low (a low-risk reference mix), so the projected growth of a typical portfolio is about 8-9% a year in rupees.
- Sentiment is scored offline from your machine (`python -m scripts.score_sentiment --refresh-news`). Scores older than 3 days are flagged stale and ignored by the optimizer; daily snapshots are kept in `sentiment_history`.
- The 20-day forecast cone on the price chart is a model range, not a promise; its centre line is a historical average.
- Explanations cover the Black-Litterman allocation only. The number check cannot catch a loosely worded causal claim that uses correct numbers.
- No taxes, fees beyond the backtest's flat cost, or inflation. The price chart shows each asset in its listing currency; every optimisation, simulation and backtest figure is in rupees.
- Free-tier services sleep after 15 idle minutes; the first request takes up to a minute.
