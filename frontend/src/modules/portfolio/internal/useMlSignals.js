// frontend/src/modules/portfolio/internal/useMlSignals.js
// NEW FILE (Phase 8)
//
// The ML-layer read models: FinBERT sentiment, the volatility/return forecast, the
// scored headlines behind one ticker's sentiment, and one ticker's fundamentals.
// All are read-only GETs/POSTs through the authenticated gateway.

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

export function useForecast() {
  // The body is empty on purpose: the server forecasts the whole universe from its own cached prices.
  return useApiData(
    'forecast',
    () => apiClient.post(`${GATEWAY}/forecast`, {}, { timeout: 70000 }),
    'Failed to load forecasts.'
  );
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
