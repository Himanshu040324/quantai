// frontend/src/modules/portfolio/OverviewHero.jsx
// NEW FILE (Phase 8)
//
// First thing the user sees: their saved profile, and a one-glance explanation of how the three
// layers divide the work. This is the product's core promise, so it is stated up front.

import { Card, Section, Stat } from '../../lib/ui';
import { formatMoney } from './internal/money';

const RISK_LABEL_DISPLAY = { conservative: 'Conservative', moderate: 'Moderate', aggressive: 'Aggressive' };

const LAYERS = [
  {
    key: 'math',
    accent: 'math',
    title: 'Math decides',
    body: 'Portfolio weights come from optimisation (Markowitz, CVaR, Black-Litterman) under hard limits. Deterministic and checkable.',
    link: '#allocate',
    linkLabel: 'See the allocation',
  },
  {
    key: 'ml',
    accent: 'ml',
    title: 'ML informs',
    body: 'Models read headlines and forecast volatility. Their output is an input to the maths, shown with how much to trust it.',
    link: '#signals',
    linkLabel: 'See the signals',
  },
  {
    key: 'genai',
    accent: 'genai',
    title: 'Gen AI explains',
    body: 'A language model words the results in plain English. It never picks a number: every figure is verified against the computed facts.',
    link: '#explain',
    linkLabel: 'Ask why',
  },
];

export default function OverviewHero({ user }) {
  return (
    <Section
      id="overview"
      title="Your plan"
      description="Allocation, risk and outcomes for the profile you saved at sign-up."
    >
      <div className="mb-6 grid grid-cols-1 gap-4 sm:grid-cols-3">
        <Stat label="Capital" value={user ? formatMoney(user.capital) : '-'} />
        <Stat
          label="Time horizon"
          value={user ? `${user.timeHorizonYears} year${user.timeHorizonYears === 1 ? '' : 's'}` : '-'}
        />
        <Stat label="Risk appetite" value={user ? RISK_LABEL_DISPLAY[user.riskLabel] : '-'} tone="accent" />
      </div>

      <h3 className="mb-2 text-sm font-semibold uppercase tracking-wide text-text-muted">How QuantAI works</h3>
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        {LAYERS.map((l) => (
          <Card key={l.key} accent={l.accent}>
            <h4 className="font-semibold text-text-main">{l.title}</h4>
            <p className="mt-1 text-sm text-text-muted">{l.body}</p>
            <a href={l.link} className="mt-2 inline-block text-sm text-secondary hover:underline">
              {l.linkLabel} →
            </a>
          </Card>
        ))}
      </div>
    </Section>
  );
}
