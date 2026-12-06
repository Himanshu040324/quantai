// frontend/src/lib/ui/Button.jsx - the one button style. `loading` disables it and announces busy state.

const VARIANTS = {
  primary:
    'bg-brand-gradient text-on-accent shadow-lg shadow-primary/25 hover:brightness-110 active:brightness-95',
  secondary:
    'border border-border bg-surface-raised/60 text-text-main hover:border-secondary hover:text-secondary',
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
      className={`rounded-xl px-4 py-2 text-sm font-semibold transition disabled:cursor-not-allowed disabled:opacity-50 disabled:shadow-none ${VARIANTS[variant]} ${className}`}
    >
      {loading && loadingLabel ? loadingLabel : children}
    </button>
  );
}
