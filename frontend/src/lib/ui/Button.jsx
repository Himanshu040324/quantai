// frontend/src/lib/ui/Button.jsx
// NEW FILE (Phase 8) - the one button style. `loading` disables it and announces busy state.

const VARIANTS = {
  primary: 'bg-primary text-on-accent hover:opacity-90',
  secondary: 'border border-border text-text-muted hover:border-secondary hover:text-secondary',
  danger: 'border border-border text-text-muted hover:border-error hover:text-error',
};

export default function Button({
  variant = 'primary',
  loading = false,
  loadingLabel,
  disabled = false,
  className = '',
  children,
  ...rest
}) {
  return (
    <button
      type="button"
      {...rest}
      disabled={disabled || loading}
      aria-busy={loading || undefined}
      className={`rounded-md px-4 py-2 text-sm font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-50 ${VARIANTS[variant]} ${className}`}
    >
      {loading && loadingLabel ? loadingLabel : children}
    </button>
  );
}
