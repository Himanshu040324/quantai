// backend/src/modules/ai-gateway/index.js
// REPLACING EXISTING FILE
//
// PUBLIC CONTRACT for the ai-gateway module.
// Other modules must import ONLY from this file — never reach into
// ai-gateway/internal/* directly. Mirrors auth/index.js's pattern of
// building the router right here rather than in a separate file.

const express = require('express');
const { requireAuth } = require('../auth'); // cross-module import via auth's public contract
const {
  getOhlcv,
  fetchOhlcvUniverse,
  getFundamentals,
  fetchFundamentalsUniverse,
  getNews,
  fetchNewsUniverse,
  getOptimalAllocation,
  getEfficientFrontier,
  getCvarAllocation,
  getBlackLittermanAllocation,
  simulatePortfolio,
  explainAllocation,
  chatWhatIf,
  runBacktest,
  getBacktestStudy,
  getEvidence,
  getSentimentUniverse,
  getTickerSentiment,
  getTickerSentimentHistory,
  getTickerHeadlines,
  getForecastModelInfo,
  getForecasts,
} = require('./internal/aiGatewayController');

const router = express.Router();

// Every ai-gateway route requires a logged-in user — this is
// dashboard/portfolio-adjacent data, not public.
router.use(requireAuth);

router.get('/market-data/ohlcv/:ticker', getOhlcv);
router.post('/market-data/ohlcv/universe/fetch', fetchOhlcvUniverse);
router.get('/market-data/fundamentals/:ticker', getFundamentals);
router.post('/market-data/fundamentals/universe/fetch', fetchFundamentalsUniverse);
router.get('/news/:ticker', getNews);
router.post('/news/universe/fetch', fetchNewsUniverse);

// Step 5 — Optimization Core (Phase 3). risk_lambda is always
// server-derived from the authenticated user's stored profile, never
// accepted from the request body — see aiGatewayController.js.
router.post('/optimize', getOptimalAllocation);
router.post('/optimize/frontier', getEfficientFrontier);
router.post('/optimize/cvar', getCvarAllocation);
// Phase 4.8 — sentiment (and, when it has skill, forecast) views blended
// with an equilibrium prior.
router.post('/optimize/black-litterman', getBlackLittermanAllocation);
// Phase 5 — Monte Carlo wealth distribution + historical stress tests.
router.post('/simulate', simulatePortfolio);
// Phase 6 — Gen AI explanations (grounded in computed numbers) and what-if chat.
router.post('/explain/allocation', explainAllocation);
router.post('/chat/what-if', chatWhatIf);
// Phase 7 — walk-forward backtest of the platform allocation versus benchmarks.
router.post('/backtest', runBacktest);
// Phase 9.3c — the saved sensitivity/ablation/robustness study.
router.get('/backtest/study', getBacktestStudy);
// Phase 9.6c — Methodology and Evidence page.
router.get('/evidence', getEvidence);
// Phase 8 — ML outputs made reachable from the browser.
router.get('/sentiment', getSentimentUniverse);
router.get('/sentiment/:ticker/history', getTickerSentimentHistory);
router.get('/sentiment/:ticker/headlines', getTickerHeadlines);
router.get('/sentiment/:ticker', getTickerSentiment);
router.get('/forecast/model', getForecastModelInfo);
router.post('/forecast', getForecasts);

module.exports = { router };