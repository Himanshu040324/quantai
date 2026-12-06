// frontend/src/modules/portfolio/internal/useBacktest.js
// NEW FILE (Phase 7)
//
// On-demand hook for the walk-forward backtest. The risk level is applied server-side from the
// saved profile; the client sends no allocation and no risk value. Same latest-request-wins
// guard as the other portfolio hooks.

import { useCallback, useRef, useState } from 'react';
import apiClient from '../../../lib/apiClient';

const BACKTEST_ENDPOINT = '/api/ai-gateway/backtest';

export function useBacktest() {
  const [status, setStatus] = useState('idle'); // idle | loading | success | error
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const requestIdRef = useRef(0);

  const run = useCallback(async () => {
    const thisRequestId = ++requestIdRef.current;
    setStatus('loading');
    try {
      const { data } = await apiClient.post(BACKTEST_ENDPOINT, {}, { timeout: 190000 });
      if (requestIdRef.current !== thisRequestId) return;
      setResult(data);
      setError(null);
      setStatus('success');
    } catch (err) {
      if (requestIdRef.current !== thisRequestId) return;
      const detail = err.response?.data?.detail;
      setResult(null);
      setError(
        err.response?.data?.errors?.[0] ||
          (typeof detail === 'string' ? detail : null) ||
          'Failed to run the backtest. Please try again.'
      );
      setStatus('error');
    }
  }, []);

  return { status, result, error, run };
}
