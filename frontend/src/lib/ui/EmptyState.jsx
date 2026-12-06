// frontend/src/lib/ui/EmptyState.jsx
// NEW FILE (Phase 8)
export default function EmptyState({ title, children }) {
  return (
    <div className="rounded-lg border border-dashed border-border px-4 py-8 text-center">
      <p className="text-sm font-medium text-text-main">{title}</p>
      {children && <p className="mt-1 text-xs text-text-muted">{children}</p>}
    </div>
  );
}
