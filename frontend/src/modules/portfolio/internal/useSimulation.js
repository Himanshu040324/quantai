// frontend/src/modules/portfolio/internal/useSimulation.js
// NEW FILE (Phase 5)
//
// On-demand hook: computes the chosen strategy's allocation, then simulates
// THAT allocation. Two sequential calls so the simulated weights are exactly
// the ones the user can see in the Optimization panel for the same strategy.
// Same latest-request-wins guard as useOptimize.

import { useCallback, useRef, useState } from 'react';
import apiClient from '../../../lib/apiClient';
import { OPTIMIZE_ENDPOINTS } from './useOptimize';

const SIMULATE_ENDPOINT = '/api/ai-gateway/simulate';

export function useSimulation() {
  const [status, setStatus] = useState('idle'); // idle | loading | success | error
  const [result, setResult] = useState(null); // { simulation, allocations, strategy }
  const [error, setError] = useState(null);
  const requestIdRef = useRef(0);

  const run = useCallback(async ({ strategy, monthlyContribution, targetAmount }) => {
    const thisRequestId = ++requestIdRef.current;
    setStatus('loading');
    try {
      const optimized = await apiClient.post(OPTIMIZE_ENDPOINTS[strategy], {});
      const allocations = optimized.data.allocations.map(({ ticker, weight }) => ({
        ticker,
        weight,
      }));
      const simulated = await apiClient.post(SIMULATE_ENDPOINT, {
        allocations,
        monthly_contribution: monthlyContribution,
        target_amount: targetAmount,
      });
      if (requestIdRef.current !== thisRequestId) return;
      setResult({ simulation: simulated.data, allocations, strategy });
      setError(null);
      setStatus('success');
    } catch (err) {
      if (requestIdRef.current !== thisRequestId) return;
      const detail = err.response?.data?.detail;
      setResult(null);
      setError(
        err.response?.data?.errors?.[0] ||
          (typeof detail === 'string' ? detail : null) ||
          'Failed to run the simulation. Please try again.'
      );
      setStatus('error');
    }
  }, []);

  return { status, result, error, run };
}
