// frontend/src/modules/portfolio/internal/useMlSignals.js
// NEW FILE (Phase 8)
//
// The ML-layer read models: FinBERT sentiment, the volatility/return forecast, the
// scored headlines behind one ticker's sentiment, and one ticker's fundamentals.
// All are read-only GETs/POSTs through the authenticated gateway.

import { useCallback, useState } from 'react';
import apiClient from '../../../lib/apiClient';
import { useApiData } from './useApiData';

const GATEWAY = '/api/ai-gateway';

export function useSentiment() {
  return useApiData(
    'sentiment',
    () => apiClient.get(`${GATEWAY}/sentiment`),
    'Failed to load sentiment scores.'
  );
}

// The forecast covers the whole universe and is slow on a cold server, so the Markets chart and the
// Signals panel share ONE in-flight request. A retry (reload) bumps the key and starts a fresh one.
const forecastRequests = new Map();
function fetchForecastOnce(key) {
  if (!forecastRequests.has(key)) {
    // The body is empty on purpose: the server forecasts the universe from its own cached prices.
    const request = apiClient.post(`${GATEWAY}/forecast`, {}, { timeout: 70000 });
    forecastRequests.set(key, request);
    request.catch(() => forecastRequests.delete(key));
  }
  return forecastRequests.get(key);
}

export function useForecast() {
  const [attempt, setAttempt] = useState(0);
  const result = useApiData(
    'forecast',
    () => fetchForecastOnce(attempt),
    'Failed to load forecasts.'
  );
  const { reload } = result;
  return { ...result, reload: useCallback(() => { setAttempt((n) => n + 1); reload(); }, [reload]) };
}

export function useHeadlines(ticker, limit = 10) {
  return useApiData(
    ticker ? `headlines:${ticker}:${limit}` : null,
    () => apiClient.get(`${GATEWAY}/sentiment/${encodeURIComponent(ticker)}/headlines`, { params: { limit } }),
    'Failed to load headlines.'
  );
}

export function useFundamentals(ticker) {
  return useApiData(
    ticker ? `fundamentals:${ticker}` : null,
    () => apiClient.get(`${GATEWAY}/market-data/fundamentals/${encodeURIComponent(ticker)}`),
    'Failed to load fundamentals.'
  );
}
