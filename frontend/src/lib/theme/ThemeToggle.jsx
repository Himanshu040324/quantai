// frontend/src/lib/theme/ThemeToggle.jsx
// NEW FILE (Phase 8)
import { useTheme } from './useTheme';

export default function ThemeToggle() {
  const { theme, toggle } = useTheme();
  const toLight = theme === 'dark';
  return (
    <button
      type="button"
      onClick={toggle}
      aria-label={toLight ? 'Switch to light theme' : 'Switch to dark theme'}
      title={toLight ? 'Light theme' : 'Dark theme'}
      className="rounded-xl border border-border bg-surface/60 px-2.5 py-1.5 text-sm text-text-muted transition-colors hover:border-secondary hover:text-secondary"
    >
      {toLight ? '☀' : '☾'}
    </button>
  );
}
