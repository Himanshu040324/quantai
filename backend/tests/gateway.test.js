// backend/tests/gateway.test.js
// Phase 4.8: the Black-Litterman gateway route. ai-service is replaced by a
// stubbed global.fetch, so no FastAPI process is needed.

process.env.JWT_ACCESS_SECRET = process.env.JWT_ACCESS_SECRET || 'test_access_secret';
process.env.JWT_REFRESH_SECRET = process.env.JWT_REFRESH_SECRET || 'test_refresh_secret';
process.env.MONGODB_URI = process.env.MONGODB_URI || 'mongodb://localhost:27017/unused';

const request = require('supertest');
const { app } = require('../server');
const { installUserModelMock } = require('./helpers/mockUserModel');

const SIGNUP = {
  email: 'gw@example.com',
  password: 'password123',
  capital: 10000000,
  timeHorizonYears: 5,
  riskLabel: 'moderate',
};

const realFetch = global.fetch;
let calls;

beforeEach(() => {
  installUserModelMock();
  calls = [];
  global.fetch = jest.fn(async (url, options) => {
    calls.push({ url: String(url), options });
    return { status: 200, json: async () => ({ allocations: [], views: [] }) };
  });
});

afterEach(() => {
  global.fetch = realFetch;
});

async function signupToken() {
  const res = await request(app).post('/api/auth/signup').send(SIGNUP);
  return res.body.accessToken;
}

describe('POST /api/ai-gateway/optimize/black-litterman', () => {
  test('rejects unauthenticated requests without calling ai-service', async () => {
    const res = await request(app).post('/api/ai-gateway/optimize/black-litterman').send({});
    expect(res.status).toBe(401);
    expect(global.fetch).not.toHaveBeenCalled();
  });

  test('forwards to ai-service with the stored risk lambda (moderate = 2.5)', async () => {
    const token = await signupToken();
    const res = await request(app)
      .post('/api/ai-gateway/optimize/black-litterman')
      .set('Authorization', `Bearer ${token}`)
      .send({ years: 5 });

    expect(res.status).toBe(200);
    expect(calls).toHaveLength(1);
    expect(calls[0].url).toMatch(/\/optimize\/black-litterman$/);
    const body = JSON.parse(calls[0].options.body);
    expect(body.risk_lambda).toBe(2.5);
    expect(body.years).toBe(5);
  });

  test('never trusts a risk_lambda sent by the client', async () => {
    const token = await signupToken();
    await request(app)
      .post('/api/ai-gateway/optimize/black-litterman')
      .set('Authorization', `Bearer ${token}`)
      .send({ risk_lambda: 0.0001 });

    expect(JSON.parse(calls[0].options.body).risk_lambda).toBe(2.5);
  });

  test('an ai-service 401 (bad internal key) is a 502, not a user 401, and is logged', async () => {
    const warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
    global.fetch = jest.fn(async () => ({ status: 401, json: async () => ({ detail: 'Unauthorized' }) }));
    const token = await signupToken();
    const res = await request(app)
      .post('/api/ai-gateway/optimize/black-litterman')
      .set('Authorization', `Bearer ${token}`)
      .send({});

    expect(res.status).toBe(502);
    expect(warn.mock.calls.some((c) => String(c[0]).includes('ai-service-rejected-internal-key'))).toBe(true);
    warn.mockRestore();
  });

  test('relays ai-service error status and body unchanged', async () => {
    global.fetch = jest.fn(async () => ({ status: 503, json: async () => ({ detail: 'no data' }) }));
    const token = await signupToken();
    const res = await request(app)
      .post('/api/ai-gateway/optimize/black-litterman')
      .set('Authorization', `Bearer ${token}`)
      .send({});

    expect(res.status).toBe(503);
    expect(res.body).toEqual({ detail: 'no data' });
  });
});

describe('POST /api/ai-gateway/simulate', () => {
  const allocations = [{ ticker: 'SPY', weight: 1 }];

  async function simulate(token, body) {
    return request(app)
      .post('/api/ai-gateway/simulate')
      .set('Authorization', `Bearer ${token}`)
      .send(body);
  }

  test('rejects unauthenticated requests without calling ai-service', async () => {
    const res = await request(app).post('/api/ai-gateway/simulate').send({ allocations });
    expect(res.status).toBe(401);
    expect(global.fetch).not.toHaveBeenCalled();
  });

  test('starts from the stored capital and horizon, forwarding the what-if inputs', async () => {
    const token = await signupToken();
    const res = await simulate(token, {
      allocations,
      monthly_contribution: 2000000,
      target_amount: 30000000,
    });

    expect(res.status).toBe(200);
    expect(calls[0].url).toMatch(/\/simulate$/);
    expect(JSON.parse(calls[0].options.body)).toEqual({
      allocations,
      initial_amount: SIGNUP.capital,
      monthly_contribution: 2000000,
      target_amount: 30000000,
      horizon_years: SIGNUP.timeHorizonYears,
    });
  });

  test('never trusts a client-supplied starting amount', async () => {
    const token = await signupToken();
    await simulate(token, { allocations, initial_amount: 999999999999 });
    expect(JSON.parse(calls[0].options.body).initial_amount).toBe(SIGNUP.capital);
  });

  test('lets the client override the horizon for what-if runs', async () => {
    const token = await signupToken();
    await simulate(token, { allocations, horizon_years: 20 });
    expect(JSON.parse(calls[0].options.body).horizon_years).toBe(20);
  });

  test('relays ai-service validation errors unchanged', async () => {
    global.fetch = jest.fn(async () => ({ status: 422, json: async () => ({ detail: 'bad weights' }) }));
    const token = await signupToken();
    const res = await simulate(token, { allocations: [] });
    expect(res.status).toBe(422);
    expect(res.body).toEqual({ detail: 'bad weights' });
  });
});

describe('Phase 6 gateway routes', () => {
  async function post(path, token, body) {
    return request(app).post(path).set('Authorization', `Bearer ${token}`).send(body);
  }

  test('both routes require authentication and do not reach ai-service without it', async () => {
    for (const path of ['/api/ai-gateway/explain/allocation', '/api/ai-gateway/chat/what-if']) {
      const res = await request(app).post(path).send({});
      expect(res.status).toBe(401);
    }
    expect(global.fetch).not.toHaveBeenCalled();
  });

  test('explain uses the stored risk lambda, ignoring any client value', async () => {
    const token = await signupToken();
    await post('/api/ai-gateway/explain/allocation', token, {
      ticker: 'GLD',
      question: 'why so low?',
      risk_lambda: 0.0001,
    });
    expect(calls[0].url).toMatch(/\/explain\/allocation$/);
    expect(JSON.parse(calls[0].options.body)).toEqual({
      ticker: 'GLD',
      risk_lambda: 2.5,
      question: 'why so low?',
    });
  });

  test('what-if starts from stored capital and horizon, ignoring client-supplied ones', async () => {
    const token = await signupToken();
    const allocations = [{ ticker: 'SPY', weight: 1 }];
    await post('/api/ai-gateway/chat/what-if', token, {
      message: 'what if I invest 20,000 a month?',
      history: [],
      allocations,
      monthly_contribution: 1000000,
      target_amount: 5000000,
      initial_amount: 1,
      horizon_years: 99,
    });
    const sent = JSON.parse(calls[0].options.body);
    expect(calls[0].url).toMatch(/\/chat\/what-if$/);
    expect(sent.initial_amount).toBe(SIGNUP.capital);
    expect(sent.horizon_years).toBe(SIGNUP.timeHorizonYears);
    expect(sent.allocations).toEqual(allocations);
    expect(sent.message).toBe('what if I invest 20,000 a month?');
  });

  test('relays an assistant-unavailable 503 unchanged', async () => {
    global.fetch = jest.fn(async () => ({ status: 503, json: async () => ({ detail: 'Assistant unavailable' }) }));
    const token = await signupToken();
    const res = await post('/api/ai-gateway/chat/what-if', token, { message: 'hi', allocations: [] });
    expect(res.status).toBe(503);
    expect(res.body).toEqual({ detail: 'Assistant unavailable' });
  });
});


describe('Phase 7 gateway route: POST /backtest', () => {
  async function post(token, body) {
    return request(app)
      .post('/api/ai-gateway/backtest')
      .set('Authorization', `Bearer ${token}`)
      .send(body);
  }

  test('requires authentication and does not reach ai-service without it', async () => {
    const res = await request(app).post('/api/ai-gateway/backtest').send({});
    expect(res.status).toBe(401);
    expect(global.fetch).not.toHaveBeenCalled();
  });

  test('uses the stored risk lambda, ignoring a client-supplied one', async () => {
    const token = await signupToken();
    await post(token, { risk_lambda: 0.0001, lookback_years: 2, cost_bps: 25 });
    expect(calls[0].url).toMatch(/\/backtest$/);
    expect(JSON.parse(calls[0].options.body)).toEqual({
      risk_lambda: 2.5,
      lookback_years: 2,
      cost_bps: 25,
    });
  });

  test('relays ai-service validation errors unchanged', async () => {
    global.fetch = jest.fn(async () => ({ status: 422, json: async () => ({ detail: 'bad window' }) }));
    const token = await signupToken();
    const res = await post(token, { lookback_years: 99 });
    expect(res.status).toBe(422);
    expect(res.body).toEqual({ detail: 'bad window' });
  });

  test('GET /evidence requires authentication and forwards to the read-only route', async () => {
    const anon = await request(app).get('/api/ai-gateway/evidence');
    expect(anon.status).toBe(401);
    expect(global.fetch).not.toHaveBeenCalled();
    const token = await signupToken();
    await request(app).get('/api/ai-gateway/evidence').set('Authorization', `Bearer ${token}`);
    expect(new URL(calls[0].url).pathname).toBe('/evidence');
    expect(calls[0].options.method).toBe('GET');
  });

  test('GET /backtest/study requires authentication', async () => {
    const res = await request(app).get('/api/ai-gateway/backtest/study');
    expect(res.status).toBe(401);
    expect(global.fetch).not.toHaveBeenCalled();
  });

  test('GET /backtest/study forwards to the read-only study route with no body', async () => {
    const token = await signupToken();
    await request(app).get('/api/ai-gateway/backtest/study').set('Authorization', `Bearer ${token}`);
    expect(calls).toHaveLength(1);
    expect(new URL(calls[0].url).pathname).toBe('/backtest/study');
    expect(calls[0].options.method).toBe('GET');
    expect(calls[0].options.body).toBeUndefined();
  });
});


describe('Phase 8 gateway routes: sentiment and forecast', () => {
  const get = (token, path) =>
    request(app).get(`/api/ai-gateway${path}`).set('Authorization', `Bearer ${token}`);

  test.each([
    ['get', '/sentiment'],
    ['get', '/sentiment/SPY'],
    ['get', '/sentiment/SPY/history'],
    ['get', '/sentiment/SPY/headlines'],
    ['get', '/forecast/model'],
    ['post', '/forecast'],
  ])('%s %s requires authentication and never reaches ai-service without it', async (m, path) => {
    const res = await request(app)[m](`/api/ai-gateway${path}`);
    expect(res.status).toBe(401);
    expect(global.fetch).not.toHaveBeenCalled();
  });

  test('sentiment routes map to the matching ai-service paths', async () => {
    const token = await signupToken();
    await get(token, '/sentiment');
    await get(token, '/sentiment/HDFCBANK.NS');
    await get(token, '/sentiment/HDFCBANK.NS/history');
    await get(token, '/sentiment/HDFCBANK.NS/headlines?limit=5');
    await get(token, '/forecast/model');
    expect(calls.map((c) => new URL(c.url).pathname)).toEqual([
      '/sentiment',
      '/sentiment/HDFCBANK.NS',
      '/sentiment/HDFCBANK.NS/history',
      '/sentiment/HDFCBANK.NS/headlines',
      '/forecast/model',
    ]);
  });

  test('a path-traversal ticker is encoded, not interpreted', async () => {
    const token = await signupToken();
    await get(token, '/sentiment/..%2F..%2Fadmin');
    expect(new URL(calls[0].url).pathname).toBe('/sentiment/..%2F..%2Fadmin');
  });

  test('POST /forecast forwards only tickers and years', async () => {
    const token = await signupToken();
    await request(app)
      .post('/api/ai-gateway/forecast')
      .set('Authorization', `Bearer ${token}`)
      .send({ tickers: ['SPY', 7], years: 3, evil: 'x', risk_lambda: 0.0001 });
    expect(JSON.parse(calls[0].options.body)).toEqual({ tickers: ['SPY', '7'], years: 3 });
  });

  test('relays ai-service errors (unknown ticker) unchanged', async () => {
    global.fetch = jest.fn(async () => ({ status: 400, json: async () => ({ detail: 'not in universe' }) }));
    const token = await signupToken();
    const res = await get(token, '/sentiment/NOPE');
    expect(res.status).toBe(400);
    expect(res.body).toEqual({ detail: 'not in universe' });
  });

  test('a down ai-service surfaces as 502, not a crash', async () => {
    global.fetch = jest.fn(async () => {
      throw new Error('connect ECONNREFUSED');
    });
    const token = await signupToken();
    expect((await get(token, '/sentiment')).status).toBe(502);
  });
});


describe('service-to-service secret', () => {
  test('is sent as X-Internal-Key only when configured', async () => {
    const env = require('../src/shared/env');
    const token = await signupToken();
    const send = () =>
      request(app)
        .post('/api/ai-gateway/backtest')
        .set('Authorization', `Bearer ${token}`)
        .send({});

    env.INTERNAL_API_KEY = '';
    await send();
    expect(calls.at(-1).options.headers['X-Internal-Key']).toBeUndefined();

    env.INTERNAL_API_KEY = 'shared-secret';
    await send();
    expect(calls.at(-1).options.headers['X-Internal-Key']).toBe('shared-secret');
    env.INTERNAL_API_KEY = '';
  });
});
