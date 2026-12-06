// frontend/src/modules/portfolio/FactsList.jsx
// NEW FILE (Phase 6)
//
// "Show the numbers behind this answer": the exact computed facts the assistant was
// given. Lets the user (or an examiner) spot-check that every figure in a reply traces
// back to a Math-layer result.

export default function FactsList({ facts }) {
  if (!facts?.length) return null;
  return (
    <details className="mt-2 text-xs text-text-muted">
      <summary className="cursor-pointer hover:text-text-main">Numbers behind this answer</summary>
      <ul className="mt-2 space-y-1">
        {facts.map((f) => (
          <li key={f.id}>
            <span className="mr-1 font-mono text-genai-text">[{f.id}]</span>
            {f.text}
          </li>
        ))}
      </ul>
    </details>
  );
}
