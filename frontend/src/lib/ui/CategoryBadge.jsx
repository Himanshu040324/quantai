// frontend/src/lib/ui/CategoryBadge.jsx
// NEW FILE (Phase 8)
// Tags every result with the layer that produced it: Math decides, ML informs, Gen AI explains.

const CATEGORIES = {
  math: { label: 'Math', cls: 'bg-math', hint: 'Computed by deterministic maths' },
  ml: { label: 'ML', cls: 'bg-ml', hint: 'Produced by a trained or pre-trained model' },
  genai: { label: 'Gen AI', cls: 'bg-genai', hint: 'Worded by a language model from computed facts' },
};

export default function CategoryBadge({ category }) {
  const c = CATEGORIES[category];
  if (!c) return null;
  return (
    <span title={c.hint} className={`rounded px-2 py-0.5 text-xs font-medium text-on-accent ${c.cls}`}>
      {c.label}
    </span>
  );
}
