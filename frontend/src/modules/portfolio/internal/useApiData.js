// frontend/src/modules/portfolio/internal/useApiData.js
// NEW FILE (Phase 8)
//
// One small data hook for the read-mostly panels (sentiment, forecast, headlines, fundamentals),
// so none of them re-implements loading / error / retry.
//
// Loading is DERIVED, not stored (same approach as useOhlcv): we record which request last
// settled and compare it with the current one during render. State is only written from the
// promise callbacks. A stale response (the key changed while it was in flight) is dropped.

import { useCallback, useEffect, useRef, useState } from 'react';

function messageFor(err, fallback) {
  const status = err.response?.status;
  if (status === 502) return 'The AI service is temporarily unavailable. It may be waking up; try again in a moment.';
  if (status === 401) return 'Your session has expired. Please log in again.';
  const detail = err.response?.data?.detail;
  if (typeof detail === 'string') return detail;
  return err.response?.data?.errors?.[0] || fallback;
}

/**
 * @param key      string identifying the request; null/undefined disables it
 * @param fetcher  () => Promise<{ data }>  (an axios call)
 * @param fallback message shown when the failure has no usable detail
 */
export function useApiData(key, fetcher, fallback = 'Something went wrong. Please try again.') {
  const [retry, setRetry] = useState(0);
  const requestKey = key ? `${key}#${retry}` : null;
  const [result, setResult] = useState({ key: null, data: null, error: null, status: null });

  const fetcherRef = useRef(fetcher);
  useEffect(() => {
    fetcherRef.current = fetcher;
  });

  useEffect(() => {
    if (!requestKey) return undefined;
    let cancelled = false;
    fetcherRef
      .current()
      .then((res) => {
        if (!cancelled) setResult({ key: requestKey, data: res.data, error: null, status: 200 });
      })
      .catch((err) => {
        if (!cancelled) {
          setResult({
            key: requestKey,
            data: null,
            error: messageFor(err, fallback),
            status: err.response?.status ?? null,
          });
        }
      });
    return () => {
      cancelled = true;
    };
  }, [requestKey, fallback]);

  const current = result.key === requestKey;
  const state = !requestKey ? 'idle' : !current ? 'loading' : result.error ? 'error' : 'success';
  return {
    state,
    data: current ? result.data : null,
    error: current ? result.error : null,
    httpStatus: current ? result.status : null,
    reload: useCallback(() => setRetry((n) => n + 1), []),
  };
}
