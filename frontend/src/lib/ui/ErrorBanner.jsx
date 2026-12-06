// frontend/src/lib/ui/ErrorBanner.jsx
// NEW FILE (Phase 8) - a failure the user can act on: says what happened, offers a retry.

export default function ErrorBanner({ message, onRetry, className = '' }) {
  if (!message) return null;
  return (
    <div
      role="alert"
      className={`flex flex-wrap items-center justify-between gap-2 rounded-md border border-error bg-error/10 px-4 py-3 text-sm text-error ${className}`}
    >
      <span>{message}</span>
      {onRetry && (
        <button
          type="button"
          onClick={onRetry}
          className="rounded border border-error px-2 py-0.5 text-xs font-medium hover:bg-error/20"
        >
          Retry
        </button>
      )}
    </div>
  );
}
