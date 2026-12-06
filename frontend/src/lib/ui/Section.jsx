// frontend/src/lib/ui/Section.jsx - a dashboard section: anchor target, heading, layer badge, intro.

import CategoryBadge from './CategoryBadge';

export default function Section({ id, title, category, description, children }) {
  const headingId = `${id}-heading`;
  return (
    <section id={id} aria-labelledby={headingId} className="scroll-mt-32 pt-14">
      <div className="mb-2 flex flex-wrap items-center gap-3">
        <span aria-hidden="true" className="h-6 w-1 rounded-full bg-brand-gradient" />
        <h2 id={headingId} className="text-2xl font-semibold text-text-main">
          {title}
        </h2>
        {category && <CategoryBadge category={category} />}
      </div>
      {description && <p className="mb-5 max-w-3xl text-sm leading-relaxed text-text-muted">{description}</p>}
      {children}
    </section>
  );
}
