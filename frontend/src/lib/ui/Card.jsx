// frontend/src/lib/ui/Card.jsx
// `accent` adds a coloured top edge in a layer colour (math | ml | genai) for headline results.

const ACCENTS = {
  math: 'before:bg-math',
  ml: 'before:bg-ml',
  genai: 'before:bg-genai',
};

export default function Card({ accent, className = '', children, ...rest }) {
  const edge = accent
    ? `before:absolute before:inset-x-5 before:top-0 before:h-0.5 before:rounded-full ${ACCENTS[accent]}`
    : '';
  return (
    <div
      {...rest}
      className={`card-surface relative rounded-2xl border border-border bg-surface p-5 ${edge} ${className}`}
    >
      {children}
    </div>
  );
}
