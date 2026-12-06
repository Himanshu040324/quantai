// frontend/src/lib/theme/useTheme.js
// NEW FILE (Phase 8)
// Light/dark preference. Stored in localStorage; the inline script in index.html applies it before
// first paint. With no saved choice the app stays dark (the original design).

import { useCallback, useState } from 'react';

const KEY = 'quantai-theme';

function readTheme() {
  return document.documentElement.getAttribute('data-theme') === 'light' ? 'light' : 'dark';
}

export function useTheme() {
  const [theme, setTheme] = useState(readTheme);

  const toggle = useCallback(() => {
    const next = readTheme() === 'light' ? 'dark' : 'light';
    document.documentElement.setAttribute('data-theme', next);
    try {
      localStorage.setItem(KEY, next);
    } catch {
      /* private mode: the choice just will not persist */
    }
    setTheme(next);
  }, []);

  return { theme, toggle };
}
