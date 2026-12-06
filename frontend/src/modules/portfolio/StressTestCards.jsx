// frontend/src/modules/portfolio/StressTestCards.jsx
// NEW FILE (Phase 5)
//
// One card per historical crisis replayed against the user's allocation.
// A scenario that cannot be replayed from real prices says so and why;
// it is never filled with an estimate.

import { formatMoney } from './internal/money';

const signedPct = (x) => `${x >= 0 ? '+' : ''}${(x * 100).toFixed(1)}%`;

function ScenarioCard({ scenario }) {
  if (scenario.status !== 'ok') {
    return (
      <div className="rounded-lg border border-border bg-surface p-4">
        <h4 className="text-sm font-semibold text-text-main">{scenario.name}</h4>
        <p className="mt-2 text-sm text-warning">Not available: {scenario.reason}</p>
      </div>
    );
  }

  const proxies = scenario.assets.filter((a) => a.proxy_used);
  const worst = [...scenario.assets].sort((a, b) => a.contribution - b.contribution)[0];

  return (
    <div className="rounded-lg border border-border bg-surface p-4">
      <h4 className="text-sm font-semibold text-text-main">{scenario.name}</h4>
      <p className="text-xs text-text-muted">
        {scenario.start_date} to {scenario.end_date}
      </p>
      <p className="mt-3 text-3xl font-semibold text-error">{signedPct(scenario.portfolio_return)}</p>
      <p className="mt-1 text-sm text-text-main">
        {formatMoney(scenario.value_before)} would have become {formatMoney(scenario.value_after)}
      </p>
      <p className="mt-1 text-xs text-text-muted">
        Worst fall along the way: {signedPct(scenario.max_drawdown)}. Biggest drag: {worst.ticker} (
        {signedPct(worst.asset_return)}).
      </p>
      {proxies.length > 0 && (
        <p className="mt-2 text-xs text-warning">
          {proxies.map((a) => `${a.ticker} was not yet listed; ${a.proxy_used} used instead`).join('; ')}.
        </p>
      )}
    </div>
  );
}

export default function StressTestCards({ scenarios }) {
  return (
    <div>
      <h3 className="mb-1 text-sm font-semibold text-text-main">Stress tests: what past crises would have done</h3>
      <p className="mb-3 text-xs text-text-muted">
        Real historical prices replayed against this allocation. A look back, not a forecast.
      </p>
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
        {scenarios.map((s) => (
          <ScenarioCard key={s.id} scenario={s} />
        ))}
      </div>
    </div>
  );
}
