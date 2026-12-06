// frontend/src/modules/portfolio/internal/useExplain.js
// NEW FILE (Phase 6)
//
// On-demand hook for POST /explain/allocation ("why was this asset weighted X%?").
// Latest-request-wins, same pattern as useOptimize.

import { useCallback, useRef, useState } from 'react';
import apiClient from '../../../lib/apiClient';

export function useExplain() {
  const [status, setStatus] = useState('idle'); // idle | loading | success | error
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const requestIdRef = useRef(0);

  const run = useCallback(async ({ ticker, question }) => {
    const thisRequestId = ++requestIdRef.current;
    setStatus('loading');
    try {
      const response = await apiClient.post('/api/ai-gateway/explain/allocation', {
        ticker,
        question: question || undefined,
      });
      if (requestIdRef.current !== thisRequestId) return;
      setData(response.data);
      setError(null);
      setStatus('success');
    } catch (err) {
      if (requestIdRef.current !== thisRequestId) return;
      const detail = err.response?.data?.detail;
      setData(null);
      setError(typeof detail === 'string' ? detail : 'Could not generate an explanation. Please try again.');
      setStatus('error');
    }
  }, []);

  return { status, data, error, run };
}
