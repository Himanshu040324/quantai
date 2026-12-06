// frontend/src/lib/ui/SlowHint.jsx
// NEW FILE (Phase 8)
//
// Free-tier hosts sleep when idle; the first request after a pause can take up to a minute.
// While something is loading, say so after a few seconds instead of leaving a silent spinner.

import { useEffect, useState } from 'react';

export default function SlowHint({ active, afterMs = 6000 }) {
  const [elapsed, setElapsed] = useState(false);

  useEffect(() => {
    if (!active) return undefined;
    const timer = setTimeout(() => setElapsed(true), afterMs);
    return () => {
      clearTimeout(timer);
      setElapsed(false);
    };
  }, [active, afterMs]);

  if (!active || !elapsed) return null;
  return (
    <p role="status" className="mt-2 text-xs text-text-muted">
      Still working. If the server was idle it is waking up, which can take up to a minute on the free
      tier. Later requests are fast.
    </p>
  );
}
