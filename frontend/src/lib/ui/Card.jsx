// frontend/src/lib/ui/Card.jsx
// NEW FILE (Phase 8)
// `accent` draws the border in a layer colour (math | ml | genai) for headline results.

const ACCENTS = { math: 'border-math', ml: 'border-ml', genai: 'border-genai' };

export default function Card({ accent, className = '', children, ...rest }) {
  return (
    <div
      {...rest}
      className={`rounded-lg border bg-surface p-4 ${accent ? ACCENTS[accent] : 'border-border'} ${className}`}
    >
      {children}
    </div>
  );
}
