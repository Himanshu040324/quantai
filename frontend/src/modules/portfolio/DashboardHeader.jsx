// frontend/src/modules/portfolio/DashboardHeader.jsx
// NEW FILE (Phase 8)
//
// Sticky top bar: brand, theme toggle, account, and section navigation. On narrow screens the
// section links become a horizontally scrollable strip under the bar (no hidden menu to find).

import ThemeToggle from '../../lib/theme/ThemeToggle';
import { Button } from '../../lib/ui';
import { SECTIONS } from './internal/sections';
import { useActiveSection } from './internal/useActiveSection';

const IDS = SECTIONS.map((s) => s.id);

export default function DashboardHeader({ email, onLogout }) {
  const active = useActiveSection(IDS);

  return (
    <header className="sticky top-0 z-30 border-b border-border bg-background/95 backdrop-blur">
      <div className="mx-auto flex max-w-5xl items-center justify-between gap-3 px-4 py-3 sm:px-6">
        <div className="flex items-baseline gap-3">
          <span className="text-lg font-bold tracking-tight text-text-main">
            Quant<span className="text-secondary">AI</span>
          </span>
          <span className="hidden text-xs text-text-muted sm:inline">Explainable portfolio optimization</span>
        </div>
        <div className="flex items-center gap-2">
          <span className="hidden max-w-48 truncate text-xs text-text-muted md:inline" title={email}>
            {email}
          </span>
          <ThemeToggle />
          <Button variant="danger" onClick={onLogout} className="px-3 py-1.5">
            Log out
          </Button>
        </div>
      </div>
      <nav aria-label="Dashboard sections" className="mx-auto max-w-5xl overflow-x-auto px-4 sm:px-6">
        <ul className="flex gap-1 whitespace-nowrap">
          {SECTIONS.map((s) => {
            const current = active === s.id;
            return (
              <li key={s.id}>
                <a
                  href={`#${s.id}`}
                  aria-current={current ? 'location' : undefined}
                  className={`block border-b-2 px-3 py-2 text-sm transition-colors ${
                    current
                      ? 'border-secondary font-medium text-text-main'
                      : 'border-transparent text-text-muted hover:text-text-main'
                  }`}
                >
                  {s.label}
                </a>
              </li>
            );
          })}
        </ul>
      </nav>
    </header>
  );
}
