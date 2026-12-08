// backend/src/modules/ai-gateway/internal/aiGatewayController.js
// REPLACING EXISTING FILE
//
// Thin handlers only — each one forwards the request to ai-service
// and relays the response verbatim. No business logic, no MongoDB
// access beyond the one explicit exception below, no reshaping of
// FastAPI's payload.
//
// Step 5 addition: the three optimize handlers (getOptimalAllocation,
// getEfficientFrontier, getCvarAllocation) each need risk_lambda,
// which is never sent by the client and never trusted from the
// client if it were — it's the server-derived value from Phase 1's
// riskMapping, stored on the user's own document. requireAuth only
// attaches { id } to req.user (see authMiddleware.js), so each
// handler does its own users.findById lookup via users' public
// contract (never users/internal/ directly) to read riskLambda.
// This is a deliberate, minimal exception to "no business logic in
// controllers" — it's an ownership-scoped read of the requesting
// user's own stored value, not new business logic.

const { proxyRequest } = require('./aiServiceClient');
const { findById } = require('../../users');
const { logAuthFailure } = require('../../../shared/authLog');

// The first call after a cold start downloads prices for all sixteen assets plus USD/INR.
const OPTIMIZE_TIMEOUT_MS = 90000;

function relay(res, { status, body }) {
  res.status(status).json(body);
}

async function getRiskLambdaForRequest(req) {
  const user = await findById(req.user.id);
  if (!user) {
    // Shouldn't happen for a valid access token, but fail loudly
    // rather than silently forwarding an undefined risk_lambda.
    logAuthFailure('user-not-found', req, `id=${req.user.id}`);
    const err = new Error('Authenticated user not found.');
    err.status = 401;
    throw err;
  }
  return user.riskLambda;
}

async function getAuthenticatedUser(req) {
  const user = await findById(req.user.id);
  if (!user) {
    logAuthFailure('user-not-found', req, `id=${req.user.id}`);
    const err = new Error('Authenticated user not found.');
    err.status = 401;
    throw err;
  }
  return user;
}

async function getOhlcv(req, res, next) {
  try {
    const { ticker } = req.params;
    const result = await proxyRequest('GET', `/market-data/ohlcv/${encodeURIComponent(ticker)}`, {
      query: { years: req.query.years },
    });
    relay(res, result);
  } catch (err) {
    next(err);
  }
}

async function fetchOhlcvUniverse(req, res, next) {
  try {
    const result = await proxyRequest('POST', '/market-data/ohlcv/universe/fetch', {
      query: { years: req.query.years },
      timeoutMs: 60000, // universe backfill is slow by design (Step 2/3) — give it room
    });
    relay(res, result);
  } catch (err) {
    next(err);
  }
}

async function getFundamentals(req, res, next) {
  try {
    const { ticker } = req.params;
    const result = await proxyRequest(
      'GET',
      `/market-data/fundamentals/${encodeURIComponent(ticker)}`,
    );
    relay(res, result);
  } catch (err) {
    next(err);
  }
}

async function fetchFundamentalsUniverse(req, res, next) {
  try {
    const result = await proxyRequest('POST', '/market-data/fundamentals/universe/fetch', {
      timeoutMs: 60000,
    });
    relay(res, result);
  } catch (err) {
    next(err);
  }
}

async function getNews(req, res, next) {
  try {
    const { ticker } = req.params;
    const result = await proxyRequest('GET', `/news/${encodeURIComponent(ticker)}`);
    relay(res, result);
  } catch (err) {
    next(err);
  }
}

async function fetchNewsUniverse(req, res, next) {
  try {
    const result = await proxyRequest('POST', '/news/universe/fetch', { timeoutMs: 60000 });
    relay(res, result);
  } catch (err) {
    next(err);
  }
}

async function getOptimalAllocation(req, res, next) {
  try {
    const riskLambda = await getRiskLambdaForRequest(req);
    const result = await proxyRequest('POST', '/optimize', {
      timeoutMs: OPTIMIZE_TIMEOUT_MS,
      body: { risk_lambda: riskLambda, years: req.body.years },
    });
    relay(res, result);
  } catch (err) {
    next(err);
  }
}

async function getEfficientFrontier(req, res, next) {
  try {
    const riskLambda = await getRiskLambdaForRequest(req);
    const result = await proxyRequest('POST', '/optimize/frontier', {
      timeoutMs: OPTIMIZE_TIMEOUT_MS,
      body: {
        risk_lambda: riskLambda,
        years: req.body.years,
        num_points: req.body.num_points,
      },
    });
    relay(res, result);
  } catch (err) {
    next(err);
  }
}

async function getCvarAllocation(req, res, next) {
  try {
    const riskLambda = await getRiskLambdaForRequest(req);
    const result = await proxyRequest('POST', '/optimize/cvar', {
      timeoutMs: OPTIMIZE_TIMEOUT_MS,
      body: { risk_lambda: riskLambda, years: req.body.years },
    });
    relay(res, result);
  } catch (err) {
    next(err);
  }
}

// Phase 4.8 — Black-Litterman. Same rule as the other optimize handlers:
// risk_lambda comes from the user's stored profile, never from the client.
async function getBlackLittermanAllocation(req, res, next) {
  try {
    const riskLambda = await getRiskLambdaForRequest(req);
    const result = await proxyRequest('POST', '/optimize/black-litterman', {
      timeoutMs: OPTIMIZE_TIMEOUT_MS,
      body: { risk_lambda: riskLambda, years: req.body.years },
    });
    relay(res, result);
  } catch (err) {
    next(err);
  }
}

// Phase 5 — Monte Carlo + stress tests. The starting amount is ALWAYS the user's stored
// capital (never a client-supplied total); the horizon defaults to the stored horizon.
// Allocations, contribution and target are the what-if inputs the client may vary.
// Validation of ranges/weights belongs to ai-service, whose 422s are relayed verbatim.
async function simulatePortfolio(req, res, next) {
  try {
    const user = await getAuthenticatedUser(req);
    const body = req.body || {};
    const result = await proxyRequest('POST', '/simulate', {
      body: {
        allocations: body.allocations,
        initial_amount: user.capital,
        monthly_contribution: body.monthly_contribution,
        target_amount: body.target_amount,
        horizon_years: body.horizon_years ?? user.timeHorizonYears,
        n_paths: body.n_paths,
        seed: body.seed,
      },
      timeoutMs: 180000, // first run downloads 2007-2020 history (and USD/INR) for the stress windows
    });
    relay(res, result);
  } catch (err) {
    next(err);
  }
}

// Phase 6 — explanations and the what-if assistant. The LLM key lives in ai-service only;
// the browser never sees it. Profile-derived values (risk_lambda, starting capital, horizon)
// come from the stored user, never from the client.
async function explainAllocation(req, res, next) {
  try {
    const riskLambda = await getRiskLambdaForRequest(req);
    const result = await proxyRequest('POST', '/explain/allocation', {
      body: { ticker: req.body?.ticker, risk_lambda: riskLambda, question: req.body?.question },
      timeoutMs: 90000,
    });
    relay(res, result);
  } catch (err) {
    next(err);
  }
}

async function chatWhatIf(req, res, next) {
  try {
    const user = await getAuthenticatedUser(req);
    const body = req.body || {};
    const result = await proxyRequest('POST', '/chat/what-if', {
      body: {
        message: body.message,
        history: body.history,
        allocations: body.allocations,
        initial_amount: user.capital,
        monthly_contribution: body.monthly_contribution,
        target_amount: body.target_amount,
        horizon_years: user.timeHorizonYears,
      },
      timeoutMs: 120000,
    });
    relay(res, result);
  } catch (err) {
    next(err);
  }
}

// Phase 7 — walk-forward backtest. risk_lambda is the stored profile value, never the client's.
// The estimation window and cost assumption may be varied by the client; ai-service validates them.
async function runBacktest(req, res, next) {
  try {
    const riskLambda = await getRiskLambdaForRequest(req);
    const body = req.body || {};
    const result = await proxyRequest('POST', '/backtest', {
      body: {
        risk_lambda: riskLambda,
        lookback_years: body.lookback_years,
        cost_bps: body.cost_bps,
      },
      timeoutMs: 420000, // the first run downloads ~20 years of history for sixteen tickers
    });
    relay(res, result);
  } catch (err) {
    next(err);
  }
}

// Phase 9.3c — the saved robustness study (19 variants, crisis windows, 2025+ period).
// Read-only and the same for every user, so nothing from the profile is forwarded.
async function getBacktestStudy(req, res, next) {
  try {
    relay(res, await proxyRequest('GET', '/backtest/study'));
  } catch (err) {
    next(err);
  }
}

// Phase 9.6c — Methodology and Evidence page: saved study summaries plus the guard evidence.
async function getEvidence(req, res, next) {
  try {
    relay(res, await proxyRequest('GET', '/evidence'));
  } catch (err) {
    next(err);
  }
}

// Phase 8 — ML outputs (FinBERT sentiment, volatility/return forecasts). All read-only:
// scores are produced offline and stored, so none of these runs a model on the request path
// except the lightweight NumPy/XGBoost forecast.
async function getSentimentUniverse(req, res, next) {
  try {
    relay(res, await proxyRequest('GET', '/sentiment'));
  } catch (err) {
    next(err);
  }
}

async function getTickerSentiment(req, res, next) {
  try {
    const { ticker } = req.params;
    relay(res, await proxyRequest('GET', `/sentiment/${encodeURIComponent(ticker)}`));
  } catch (err) {
    next(err);
  }
}

async function getTickerSentimentHistory(req, res, next) {
  try {
    const { ticker } = req.params;
    relay(res, await proxyRequest('GET', `/sentiment/${encodeURIComponent(ticker)}/history`));
  } catch (err) {
    next(err);
  }
}

async function getTickerHeadlines(req, res, next) {
  try {
    const { ticker } = req.params;
    relay(
      res,
      await proxyRequest('GET', `/sentiment/${encodeURIComponent(ticker)}/headlines`, {
        query: { limit: req.query.limit },
      }),
    );
  } catch (err) {
    next(err);
  }
}

async function getForecastModelInfo(req, res, next) {
  try {
    relay(res, await proxyRequest('GET', '/forecast/model'));
  } catch (err) {
    next(err);
  }
}

async function getForecasts(req, res, next) {
  try {
    // Forward only the two fields ai-service accepts; anything else in the body is dropped.
    const { tickers, years } = req.body || {};
    const body = {};
    if (Array.isArray(tickers)) body.tickers = tickers.slice(0, 20).map(String);
    if (years !== undefined) body.years = years;
    relay(res, await proxyRequest('POST', '/forecast', { body, timeoutMs: 60000 }));
  } catch (err) {
    next(err);
  }
}

module.exports = {
  getSentimentUniverse,
  getTickerSentiment,
  getTickerSentimentHistory,
  getTickerHeadlines,
  getForecastModelInfo,
  getForecasts,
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
};