// frontend/src/lib/ui/CategoryBadge.jsx
// Tags every result with the layer that produced it: Math decides, ML informs, Gen AI explains.

const CATEGORIES = {
  math: { label: 'Math', cls: 'bg-math/15 text-math-text ring-math/40', hint: 'Computed by deterministic maths' },
  ml: { label: 'ML', cls: 'bg-ml/15 text-ml-text ring-ml/40', hint: 'Produced by a trained or pre-trained model' },
  genai: { label: 'Gen AI', cls: 'bg-genai/15 text-genai-text ring-genai/40', hint: 'Worded by a language model from computed facts' },
};

export default function CategoryBadge({ category }) {
  const c = CATEGORIES[category];
  if (!c) return null;
  return (
    <span
      title={c.hint}
      className={`inline-block rounded-full px-2.5 py-0.5 text-xs font-semibold ring-1 ring-inset ${c.cls}`}
    >
      {c.label}
    </span>
  );
}
