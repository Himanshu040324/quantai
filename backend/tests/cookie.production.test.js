// backend/tests/cookie.production.test.js
// NEW FILE (Phase 7)
//
// The frontend and API are different sites in production, so the refresh cookie must be
// SameSite=None; Secure there, and stay Lax locally. The module registry is reset per call
// so NODE_ENV can differ between the two cases.

process.env.JWT_ACCESS_SECRET = process.env.JWT_ACCESS_SECRET || 'test_access_secret';
process.env.JWT_REFRESH_SECRET = process.env.JWT_REFRESH_SECRET || 'test_refresh_secret';
process.env.MONGODB_URI = process.env.MONGODB_URI || 'mongodb://localhost:27017/unused';

const request = require('supertest');

const BODY = {
  email: 'cookie@example.com',
  password: 'password123',
  capital: 10000000,
  timeHorizonYears: 5,
  riskLabel: 'moderate',
};

async function signupCookie(nodeEnv) {
  const previous = process.env.NODE_ENV;
  process.env.NODE_ENV = nodeEnv;
  jest.resetModules(); // so env.js and the controller re-read NODE_ENV
  try {
    const { app } = require('../server');
    const { installUserModelMock } = require('./helpers/mockUserModel');
    installUserModelMock();
    const res = await request(app).post('/api/auth/signup').send(BODY);
    return res.headers['set-cookie'][0];
  } finally {
    process.env.NODE_ENV = previous;
  }
}

test('production refresh cookie is SameSite=None; Secure; HttpOnly', async () => {
  const cookie = await signupCookie('production');
  expect(cookie).toMatch(/SameSite=None/i);
  expect(cookie).toMatch(/Secure/);
  expect(cookie).toMatch(/HttpOnly/);
});

test('development refresh cookie stays SameSite=Lax and is not Secure', async () => {
  const cookie = await signupCookie('development');
  expect(cookie).toMatch(/SameSite=Lax/i);
  expect(cookie).not.toMatch(/Secure/);
});
