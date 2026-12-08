// frontend/src/modules/portfolio/DashboardHeader.jsx
//
// Sticky glass top bar: brand, theme toggle, account, and pill navigation. On narrow screens the
// section links become a horizontally scrollable strip under the bar (no hidden menu to find).

import { Link } from 'react-router-dom';
import ThemeToggle from '../../lib/theme/ThemeToggle';
import { Button, Logo } from '../../lib/ui';
import { SECTIONS } from './internal/sections';
import { useActiveSection } from './internal/useActiveSection';

const IDS = SECTIONS.map((s) => s.id);

export default function DashboardHeader({ email, onLogout }) {
  const active = useActiveSection(IDS);

  return (
    <header className="sticky top-0 z-30 border-b border-border bg-background/75 backdrop-blur-xl">
      <div className="mx-auto flex max-w-6xl items-center justify-between gap-3 px-4 py-3 sm:px-6">
        <Logo />
        <div className="flex items-center gap-2">
          <span
            className="hidden max-w-48 truncate rounded-full border border-border bg-surface/60 px-3 py-1 text-xs text-text-muted md:inline"
            title={email}
          >
            {email}
          </span>
          <Link
            to="/methodology"
            className="rounded-full px-3 py-1.5 text-sm text-text-muted hover:bg-surface-raised hover:text-text-main"
          >
            Methodology
          </Link>
          <ThemeToggle />
          <Button variant="danger" onClick={onLogout} className="px-3 py-1.5">
            Log out
          </Button>
        </div>
      </div>
      <nav aria-label="Dashboard sections" className="mx-auto max-w-6xl overflow-x-auto px-4 pb-3 sm:px-6">
        <ul className="flex gap-1.5 whitespace-nowrap">
          {SECTIONS.map((s) => {
            const current = active === s.id;
            return (
              <li key={s.id}>
                <a
                  href={`#${s.id}`}
                  aria-current={current ? 'location' : undefined}
                  className={`block rounded-full px-3.5 py-1.5 text-sm transition ${
                    current
                      ? 'bg-brand-gradient font-semibold text-on-accent shadow-md shadow-primary/25'
                      : 'text-text-muted hover:bg-surface-raised hover:text-text-main'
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
