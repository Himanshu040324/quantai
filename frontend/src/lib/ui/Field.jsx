// frontend/src/lib/ui/Field.jsx
// NEW FILE (Phase 8) - a label wrapping a control, so the control is always labelled.
export default function Field({ label, hint, className = '', children }) {
  return (
    <label className={`block text-sm font-medium text-text-main ${className}`}>
      {label}
      {children}
      {hint && <span className="mt-1 block text-xs text-text-muted">{hint}</span>}
    </label>
  );
}
