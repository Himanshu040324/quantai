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
  const allocations = [{ ticker: 'AAPL', weight: 1 }];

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
