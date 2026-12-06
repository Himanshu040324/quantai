// frontend/src/modules/auth/AuthLayout.jsx - split-screen frame for login and signup.
// Left: what the product is (hidden on small screens). Right: the form.

import ThemeToggle from '../../lib/theme/ThemeToggle';
import { Logo } from '../../lib/ui';

const PILLARS = [
  { tone: 'bg-math', title: 'Math decides', body: 'Weights come from constrained optimisation you can check.' },
  { tone: 'bg-ml', title: 'ML informs', body: 'News sentiment and volatility forecasts, shown with their error.' },
  { tone: 'bg-genai', title: 'Gen AI explains', body: 'Plain-English reasons, every number verified.' },
];

function Sparkline() {
  return (
    <svg viewBox="0 0 320 90" className="h-24 w-full" fill="none" aria-hidden="true">
      <defs>
        <linearGradient id="spark-fill" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="var(--color-secondary)" stopOpacity="0.35" />
          <stop offset="1" stopColor="var(--color-secondary)" stopOpacity="0" />
        </linearGradient>
      </defs>
      <path d="M0 70 L30 62 L60 66 L90 48 L120 54 L150 36 L180 42 L210 24 L240 30 L270 14 L320 8 L320 90 L0 90 Z" fill="url(#spark-fill)" />
      <path d="M0 70 L30 62 L60 66 L90 48 L120 54 L150 36 L180 42 L210 24 L240 30 L270 14 L320 8" stroke="var(--color-secondary)" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

export default function AuthLayout({ title, subtitle, children, footer }) {
  return (
    <div className="page-atmosphere grid min-h-screen bg-background lg:grid-cols-[1.05fr_1fr]">
      <aside className="relative hidden overflow-hidden border-r border-border lg:flex lg:flex-col lg:justify-between lg:p-12">
        <div aria-hidden="true" className="grid-dots absolute inset-0 opacity-60 [mask-image:radial-gradient(ellipse_at_30%_20%,black,transparent_70%)]" />
        <Logo className="relative" />
        <div className="relative max-w-md">
          <h2 className="font-display text-4xl font-semibold leading-tight text-text-main">
            Portfolio optimisation you can <span className="text-brand-gradient">actually explain.</span>
          </h2>
          <p className="mt-4 text-text-muted">
            Forecasts feed the maths. The maths picks the allocation. A language model tells you why, and never
            gets to pick a number.
          </p>
          <ul className="mt-8 space-y-4">
            {PILLARS.map((p) => (
              <li key={p.title} className="flex gap-3">
                <span aria-hidden="true" className={`mt-1.5 h-2.5 w-2.5 shrink-0 rounded-full ${p.tone}`} />
                <p className="text-sm text-text-muted">
                  <span className="font-semibold text-text-main">{p.title}.</span> {p.body}
                </p>
              </li>
            ))}
          </ul>
        </div>
        <div className="relative max-w-md rounded-2xl border border-border bg-surface/60 p-4 backdrop-blur">
          <Sparkline />
        </div>
      </aside>

      <div className="flex flex-col px-4 py-6 sm:px-8">
        <div className="flex items-center justify-between">
          <Logo className="lg:invisible" />
          <ThemeToggle />
        </div>
        <main className="mx-auto flex w-full max-w-md flex-1 items-center py-8">
          <div className="w-full">
            <h1 className="text-3xl font-semibold text-text-main">{title}</h1>
            <p className="mb-8 mt-2 text-sm text-text-muted">{subtitle}</p>
            {children}
            <div className="mt-6 text-center text-sm text-text-muted">{footer}</div>
          </div>
        </main>
        <p className="mx-auto max-w-md pb-2 text-center text-xs text-text-muted">
          Educational project. Nothing here is financial advice.
        </p>
      </div>
    </div>
  );
}
