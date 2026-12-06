// frontend/src/lib/ui/Skeleton.jsx
// NEW FILE (Phase 8) - placeholder shaped like the content that is loading.

export default function Skeleton({ className = 'h-4 w-full', label = 'Loading' }) {
  return (
    <div
      role="status"
      aria-label={label}
      className={`animate-pulse rounded bg-border/60 ${className}`}
    />
  );
}
