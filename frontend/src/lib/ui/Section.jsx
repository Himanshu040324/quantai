// frontend/src/lib/ui/Section.jsx
// NEW FILE (Phase 8) - a dashboard section: anchor target, heading, layer badge, intro.

import CategoryBadge from './CategoryBadge';

export default function Section({ id, title, category, description, children }) {
  const headingId = `${id}-heading`;
  return (
    <section id={id} aria-labelledby={headingId} className="scroll-mt-28 pt-10">
      <div className="mb-1 flex flex-wrap items-center gap-2">
        <h2 id={headingId} className="text-xl font-semibold text-text-main">
          {title}
        </h2>
        {category && <CategoryBadge category={category} />}
      </div>
      {description && <p className="mb-4 max-w-3xl text-sm text-text-muted">{description}</p>}
      {children}
    </section>
  );
}
