# QuantAI

[![CI](https://github.com/Himanshu040324/quantai/actions/workflows/ci.yml/badge.svg)](https://github.com/Himanshu040324/quantai/actions/workflows/ci.yml)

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
| 2-layer LSTM (return/volatility), XGBoost trend + volatility, Ridge meta-model | **Trained here** on 5 years of the original eight tickers (four of which are still in the universe); exported as small arrays and served in NumPy (no PyTorch at runtime). The XGBoost volatility model is used because it beat the persistence baseline in the 16-asset ML study (95% CI of the error reduction above zero, 39 of 39 folds; recorded in `models/manifest.json`). The return forecast showed no skill, so it is shown as a labelled historical average, never as a prediction |
| FinBERT sentiment (`ProsusAI/finbert`) | **Pre-built**, inference only. Scored daily by a GitHub Actions job (`.github/workflows/sentiment.yml`) and stored in MongoDB. Not deployed in the API (does not fit 512 MB) |
| Language model (Groq `openai/gpt-oss-20b`) | **Pre-built API**, narration and request parsing only |
| Black-Litterman, optimizers, Monte Carlo, backtest | **Mathematics**, nothing is learned |

## Honest results

These are the numbers as measured. None of them is cherry-picked, and several are unflattering on purpose.

**Return forecasting has no demonstrated skill.** The ML study (`ai-service/reports/ml_study.json`, rules fixed in advance in `docs/ML_Study_Protocol.md`) tested Ridge, ElasticNet, XGBoost and their ensemble on all 16 assets, 39 walk-forward folds, Mar 2008 to Nov 2026, 74,283 test rows. Against the pre-registered reference (each asset's historical mean) XGBoost technically passes the rule (out-of-sample R² +1.35%, Diebold-Mariano p 0.001, 25 of 39 folds; row `returns.comparisons.xgboost`), but no asset is significant on its own after Holm correction, and simply predicting zero also beats the historical mean (R² +1.0%). A check added after seeing the results, and labelled as such, compares every model with predicting zero: none beats it (XGBoost R² +0.35%, p 0.42; row `returns.secondary_vs_zero`). Power (row `returns.power_vs_zero`): 19 years of test data can only reliably detect an R² of about 5.5%; confirming XGBoost's +0.35% would take about 4,800 years. So the app serves the historical prior as the return forecast, labelled as such, and the forecaster does not drive the optimizer.

**Volatility is predictable.** In the same study XGBoost's 20-day volatility error is 14.6% lower than persistence (MAE 0.0565 vs 0.0661; 95% CI of the gain [+0.0072, +0.0128]; wins 39 of 39 folds; row `volatility.comparisons.xgboost`). Part of that is plain mean reversion, but XGBoost also beats an AR(1) in log-volatility (0.0606; gain CI [+0.0032, +0.0054], 38 of 39 folds) and EWMA (0.0612; CI [+0.0025, +0.0073], 33 of 39; rows `volatility.beyond_mean_reversion_comparisons`). The gain is significant after Holm correction on 14 of 16 assets; the two exceptions are the US Treasury ETFs (IEF, TLT). The served volatility gate in `models/manifest.json` cites this row.

**Universe.** Sixteen assets chosen by a written rule (`ai-service/modules/market_data/internal/universe.py`): broad, liquid instruments with history from before 2008, one slot per asset class (two for the large classes). India equity (Sensex index plus eight large Nifty stocks), US equity (SPY, QQQ), international equity (EFA, EEM), government bonds (TLT, IEF) and gold (GLD). The earlier single US stocks (AAPL, MSFT, NVDA) were removed: they were picked with hindsight. All maths runs in **INR**: US-listed assets are converted with the daily USD/INR rate, so rupee moves count as return and risk.

**Strategy backtest** (walk-forward, monthly rebalance, 3-year estimation window, 10 bps cost, Feb 2008 to Dec 2026, 227 rebalances, so the 2008 crisis is out-of-sample; moderate risk, risk-aversion 2.5):

Every strategy uses the same dates, data window, 10 bps cost and monthly rebalance. "Under water" is the longest stretch below a previous peak. Source: `ai-service/reports/backtest_main.json` (Table 1 in `reports/tables/`).

| Strategy | CAGR | Volatility | Sharpe | Sortino | Max drawdown | CVaR 95% (daily) | Worst full year | Longest under water | Turnover / month |
|---|---|---|---|---|---|---|---|---|---|
| **QuantAI allocation** (Black-Litterman prior) | 12.6% | 9.2% | 1.30 | 1.94 | −16.2% | −1.25% | −2.0% (2022) | 12 months | 5.4% |
| Historical-mean Markowitz | 12.7% | 14.0% | 0.90 | 1.28 | −33.4% | −2.04% | −14.5% (2022) | 31 months | 22.2% |
| Minimum CVaR (platform optimizer) | 12.2% | 9.1% | 1.28 | 1.92 | −14.7% | −1.22% | −2.8% (2022) | 18 months | 11.4% |
| Minimum variance | 12.2% | 8.9% | 1.30 | 1.96 | −14.7% | −1.19% | −2.1% (2022) | 16 months | 6.3% |
| Risk parity | 13.0% | 9.7% | 1.28 | 1.89 | −18.7% | −1.32% | −2.2% (2022) | 16 months | 4.1% |
| 60/40 (equities / Treasuries) | 12.5% | 10.2% | 1.17 | 1.75 | −20.1% | −1.40% | −4.4% (2022) | 20 months | 3.8% |
| Equal weight | 14.2% | 13.1% | 1.06 | 1.55 | −34.9% | −1.87% | +0.5% (2011) | 14 months | 4.1% |
| S&P BSE Sensex (price index) | 8.6% | 19.7% | 0.51 | 0.73 | −56.3% | −2.91% | −24.6% (2011) | 37 months | 0% |

- The platform beats the Sensex benchmark with statistical confidence (Sharpe difference +0.80, 95% CI [+0.42, +1.18]) and beats historical-mean Markowitz (+0.40, CI [+0.10, +0.70]).
- It does **not** beat equal weight on Sharpe with confidence: +0.25 with an interval [−0.00, +0.51] that only just includes zero. Equal weight earns a higher CAGR (14.2% vs 12.6%). What the platform delivers is lower risk: volatility 9.2% against 13.1%, and a maximum drawdown of −16% against −35%.
- **The platform is statistically indistinguishable from the simple risk-based baselines.** Its Sharpe ratio minus minimum variance is +0.00 (CI [−0.15, +0.15]); minus risk parity +0.02 (CI [−0.08, +0.14]); minus minimum CVaR +0.02 (CI [−0.16, +0.21]). So the benefit comes from diversifying risk across asset classes, not from the Black-Litterman return estimates. Of all strategies, only risk parity beats equal weight with confidence, and only just (+0.22, CI [+0.00, +0.47]).
**Sensitivity and robustness** (`ai-service/reports/backtest_study.json`, `python -m scripts.backtest_study`, also shown in the dashboard's Historical backtest section together with a drawdown-and-recovery chart; 19 variants, each changing one setting, platform minus equal weight with 95% block-bootstrap intervals):

- **Where the platform wins: drawdown and tail loss.** Production: maximum drawdown −16.2% vs −34.9% (difference +18.7 points, CI [+4.8, +23.4]); daily CVaR 95% better by 0.62 points (CI [+0.46, +0.79]). The drawdown advantage holds in 18 of 19 variants (costs 0-50 bps, quarterly/annual rebalance, 1-5 year windows, risk aversion 1.2-8, listing currency, equal-weight or perturbed prior, EWMA volatilities). It disappears only when delta is calibrated from each window's own returns, which makes the prior more aggressive (drawdown −27%).
- **Where it does not win: Sharpe ratio.** The Sharpe difference is +0.09 to +0.27 in every variant except calibrated delta (−0.04), but the interval includes zero in 15 of 19. The four that exclude it (quarterly rebalance, equal-weight prior, perturbed prior, EWMA volatilities) have lower bounds of +0.00 to +0.07; across 19 overlapping tests a few such passes are expected by chance, so they are not evidence of a Sharpe advantage. This matches DeMiguel, Garlappi and Uppal (2009): optimised portfolios rarely beat 1/N on risk-adjusted return out of sample.
- **Crisis sub-periods:** 2008 +4.8% vs −19.7% (drawdown −13.7% vs −34.9%); 2015-16 drawdown −5.8% vs −10.0%; COVID 2020 drawdown −16.2% vs −24.6%. In 2018 and 2022 the drawdown difference is not significant, and the platform's return trailed equal weight in 2018, 2020 and 2022.
- **Currency:** in each asset's listing currency (no INR conversion, roughly a hedged investor) the platform's CAGR falls from 12.6% to 8.6% and equal weight's from 14.2% to 11.8%. Rupee depreciation is a large part of the headline returns; the drawdown advantage survives.
- **Prior and parameters:** the stated reference mix is not special. An equal-weight or randomly perturbed (±30%) prior gives similar results. Weights depend on delta and lambda only through their ratio, and adding the 6.5% risk-free rate changes nothing (both are checked by tests).
- **Ablation:** sentiment cannot be backtested (about 30 days of headlines), and production feeds no ML forecast into the optimizer. Replacing sample volatilities with EWMA (a causal volatility forecast that also beats persistence in the ML study) leaves the result unchanged (Sharpe +0.25, drawdown −17.0%). A better volatility forecast would not improve this allocation.
- **Holdout:** no untouched data exists (every date has been seen). 2025 onward, reported separately: +18.2% vs +14.8%, Sharpe difference not significant. The production configuration hash is frozen in the report, so data after 8 Dec 2026 is a genuine forward holdout.

- The risk dial is real but uneven: conservative (risk-aversion 4.0) / moderate (2.5) / aggressive (1.2) give volatility 8.9% / 9.2% / 11.4% and maximum drawdown −15.6% / −16.2% / −25.8%. Conservative and moderate are close because the 25% single-asset cap binds on bonds.
- Part of the diversification benefit is the rupee: bonds and gold are US-listed here, and the rupee depreciated against the dollar over the period. Reporting a local-currency version is part of a later chunk.
- Survivorship bias remains for the eight Indian single stocks (today's large caps that were listed in 2005). The Sensex benchmark is a price index, so it omits about 1% a year of dividends and is understated.
- Sentiment views cannot be backtested (only ~30 days of headlines exist), so the backtested platform allocation is the production allocation *without* sentiment.
- The served model files were trained on the earlier eight-asset data (four of those tickers are still in the universe). The study shows the same recipe works on 14 of the 16 assets when refitted on them, but the served files have not been refitted yet (that needs the LSTM retrained on Colab, because both share one feature scaler). Until then, forecasts for the other twelve assets are labelled **unvalidated** in the app.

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

## Reproducing the reported numbers

One command regenerates every study, table and figure from a frozen price snapshot:

```bash
cd ai-service
pip install -r requirements.lock.txt   # exact versions the reports were produced with
python -m scripts.reproduce            # about 20 minutes; creates data_snapshot/ first if absent (needs MongoDB)
```

It runs the ML study (which retrains every candidate model in each of the 39 folds), the volatility walk-forward, the main backtest (`reports/backtest_main.json`, the strategy table above) and the robustness study. It then writes `reports/tables/` (Markdown and CSV) and `reports/figures/` (SVG) directly from those reports, so no number is typed by hand. Finally it compares 632 headline numbers with the previous run in `reports/reproduce_check.json`. With the same snapshot they must agree to within 1e-6, and verdicts must match exactly; otherwise the command fails. This was verified from a fresh clone: no differences, and every table and figure was byte-identical. It does not retrain the served model bundle in `models/`: that is a gated step, and it would spend the once-only test split.

Every report carries a `run_manifest`: the git commit and whether the tree had uncommitted changes, Python and library versions, the fixed seeds, and a SHA-256 of the exact price bars used. The snapshot (`python -m scripts.snapshot_data`) stores each file's hash and is refused if a file no longer matches. The same prices give the same hash whether they come from MongoDB or a snapshot. The snapshot is raw Yahoo Finance data, so it is not committed; without it, the first run re-downloads prices, which Yahoo may since have revised, and the data hash in the manifest shows whether the inputs match.

The project report is written in `docs/report/report_template.md`. Every number, table and figure in it is a placeholder filled from the reports by `python -m scripts.build_report` (also run by `reproduce`), which writes `docs/report/report.md`. An unknown placeholder stops the build, and CI fails if the built report is out of date.

The app's **Methodology** page (`/methodology`) shows the same findings, each claim with its numbers and source report, plus the explanation-guard evidence (Table 8): 13 adversarial replies run through the real guard. It catches invented, misquoted and user-injected numbers. It wrongly rejects two true statements (a correct sum, a unit change). It misses four wrong ones, because it checks numbers, not meaning: a flipped sign, a real number attached to the wrong asset, a number spelled out in words, and a causal claim with no number.

## Tests

| Suite | Command | Needs |
|---|---|---|
| AI service (offline, 501 tests) | `cd ai-service && python -m pytest` | MongoDB (uses the `quantai_test` database only) |
| AI service, real Groq | `python -m pytest -m llm` | Groq key; sends synthetic data only |
| Gateway + auth | `cd backend && npm test` | nothing |
| Full user journey on the live stack | `cd backend && E2E=1 npx jest tests/e2e.live.test.js --runInBand` | both servers running, Groq key |
| Frontend | `cd frontend && npm run lint && npm run build` | nothing |

All three suites run on every push in GitHub Actions (`.github/workflows/ci.yml`), against a throwaway MongoDB container, so no secrets are needed. CI also regenerates `reports/tables` and `reports/figures` from the committed reports and fails if they differ from the committed files.

## Deploy

Free-tier deployment (Vercel + Render + Atlas M0 + Groq) is in [docs/Deployment.md](docs/Deployment.md); `render.yaml` and `frontend/vercel.json` are ready.

## Known limitations

- Expected returns are the equilibrium prior plus gentle sentiment views; the ML forecaster does not move them (no measured skill).
- The Black-Litterman prior uses a stated asset-class reference mix (30% India equity, 20% US, 15% international, 25% bonds, 10% gold) because market-cap weights do not exist for ETFs and indices. Its influence is tested in the backtest robustness study: an equal-weight or randomly perturbed prior gives similar results. The prior gives excess returns, so a stated risk-free rate of 6.5% a year (roughly the Indian 10-year yield, an assumption set in `optimization/internal/constants.py`) is added to get the expected returns shown and simulated. It shifts every asset equally, so it does not change the allocation or any backtest number. The prior's own level is still low (a low-risk reference mix), so the projected growth of a typical portfolio is about 8-9% a year in rupees.
- Sentiment for all 16 assets is scored every morning (07:00 IST) by a GitHub Actions job, so it stays fresh with no machine running. It needs the repository secret `MONGODB_URI`, and Atlas must accept connections from GitHub's runners. A failed run opens a GitHub issue (labelled `sentiment-job-failure`), and the next successful run closes it. Meanwhile the app keeps working: each asset shows when it was last scored, and scores older than 3 days are flagged stale and ignored by the optimizer. It can also be run by hand: `python -m scripts.score_sentiment --refresh-news`. Daily snapshots are kept in `sentiment_history`. GitHub pauses scheduled workflows after 60 days without repository activity.
- The 20-day forecast cone on the price chart is a model range, not a promise; its centre line is a historical average.
- Explanations cover the Black-Litterman allocation only. The number check cannot catch a loosely worded causal claim that uses correct numbers.
- No taxes, fees beyond the backtest's flat cost, or inflation. The price chart shows each asset in its listing currency; every optimisation, simulation and backtest figure is in rupees.
- Free-tier services sleep after 15 idle minutes; the first request takes up to a minute.
