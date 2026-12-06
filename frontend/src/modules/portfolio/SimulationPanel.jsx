// frontend/src/modules/portfolio/SimulationPanel.jsx
// NEW FILE (Phase 5)
//
// Monte Carlo + stress-test section of the dashboard. Math-tagged (green).
// The user picks the strategy, an optional monthly contribution and an optional
// goal; the starting amount and horizon always come from their saved profile
// (the server enforces this). Results are presented as plain probability statements
// first, with the fan chart and assumptions behind them.

import { useState } from 'react';
import { useAuth } from '../auth/authContext';
import StressTestCards from './StressTestCards';
import WhatIfChat from './WhatIfChat';
import WealthFanChart from './WealthFanChart';
import { formatMoney, formatProbability, toMinorUnits } from './internal/money';
import { useSimulation } from './internal/useSimulation';

const STRATEGIES = [
  { key: 'markowitz', label: 'Markowitz' },
  { key: 'cvar', label: 'CVaR' },
  { key: 'black-litterman', label: 'Black-Litterman' },
];

const inputClass =
  'mt-1 w-full rounded-md border border-border bg-background px-3 py-2 text-sm text-text-main';

function Field({ label, children }) {
  return (
    <label className="block text-sm text-text-muted">
      {label}
      {children}
    </label>
  );
}

function Headline({ simulation, years }) {
  const { probability_of_target: pTarget, probability_of_loss: pLoss, target_amount: target } = simulation;
  return (
    <div className="rounded-lg border border-math bg-surface p-4">
      {pTarget != null && (
        <p className="text-lg text-text-main">
          <span className="font-semibold text-math">{formatProbability(pTarget)}</span> probability of
          reaching {formatMoney(target)} in {years} year{years === 1 ? '' : 's'}.
        </p>
      )}
      <p className="text-lg text-text-main">
        <span className="font-semibold text-error">{formatProbability(pLoss)}</span> probability of ending
        below the {formatMoney(simulation.total_contributed)} you put in.
      </p>
      <p className="mt-2 text-sm text-text-muted">
        Median outcome {formatMoney(simulation.terminal.p50)}; in a bad case (5th percentile){' '}
        {formatMoney(simulation.terminal.p5)}; in a good case (95th) {formatMoney(simulation.terminal.p95)}.
        Based on {simulation.n_paths.toLocaleString()} simulated futures.
      </p>
    </div>
  );
}

function Assumptions({ simulation }) {
  const a = simulation.assumptions;
  return (
    <div className="rounded-lg border border-border bg-surface p-4">
      <h3 className="mb-2 text-sm font-semibold text-text-main">Assumptions behind these numbers</h3>
      <p className="mb-2 text-sm text-text-muted">
        Portfolio expected return {(a.portfolio_expected_return * 100).toFixed(1)}% a year, volatility{' '}
        {(a.portfolio_volatility * 100).toFixed(1)}% a year (Black-Litterman posterior, {a.n_views} view
        {a.n_views === 1 ? '' : 's'}).
      </p>
      <ul className="list-disc space-y-1 pl-5 text-xs text-text-muted">
        {simulation.notes.map((n) => (
          <li key={n}>{n}</li>
        ))}
      </ul>
    </div>
  );
}

export default function SimulationPanel() {
  const { user } = useAuth();
  const [strategy, setStrategy] = useState('black-litterman');
  const [monthly, setMonthly] = useState('');
  const [target, setTarget] = useState('');
  const [inputError, setInputError] = useState(null);
  const sim = useSimulation();

  const handleRun = () => {
    const monthlyMinor = monthly === '' ? 0 : toMinorUnits(monthly);
    const targetMinor = target === '' ? undefined : toMinorUnits(target);
    if (monthlyMinor === null || targetMinor === null || targetMinor === 0) {
      setInputError('Enter amounts as positive numbers (or leave them blank).');
      return;
    }
    setInputError(null);
    sim.run({ strategy, monthlyContribution: monthlyMinor, targetAmount: targetMinor });
  };

  const years = user?.timeHorizonYears;

  return (
    <div className="mt-10">
      <div className="mb-1 flex items-center gap-2">
        <h2 className="text-lg font-semibold text-text-main">Future Simulation</h2>
        <span className="rounded bg-math px-2 py-0.5 text-xs font-medium text-text-main">Math</span>
      </div>
      <p className="mb-4 text-sm text-text-muted">
        Simulates thousands of possible futures for your allocation over your {years}-year horizon,
        starting from your {user ? formatMoney(user.capital) : 'saved capital'}, and replays past crises
        against it.
      </p>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
        <Field label="Strategy to simulate">
          <select className={inputClass} value={strategy} onChange={(e) => setStrategy(e.target.value)}>
            {STRATEGIES.map((s) => (
              <option key={s.key} value={s.key}>
                {s.label}
              </option>
            ))}
          </select>
        </Field>
        <Field label="Monthly investment (INR, optional)">
          <input className={inputClass} type="number" min="0" inputMode="decimal" value={monthly} onChange={(e) => setMonthly(e.target.value)} />
        </Field>
        <Field label="Goal amount (INR, optional)">
          <input className={inputClass} type="number" min="0" inputMode="decimal" value={target} onChange={(e) => setTarget(e.target.value)} />
        </Field>
      </div>

      <button
        onClick={handleRun}
        disabled={sim.status === 'loading'}
        className="mt-4 rounded-md bg-primary px-4 py-2 text-sm font-medium text-text-main transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-50"
      >
        {sim.status === 'loading' ? 'Simulating...' : 'Run simulation'}
      </button>
      {sim.status === 'loading' && (
        <p className="mt-2 text-xs text-text-muted">
          The first run downloads 2008 and 2020 price history for the stress tests and can take a minute.
        </p>
      )}

      {(inputError || sim.status === 'error') && (
        <div className="mt-4 rounded-md border border-error bg-error/10 px-4 py-3 text-sm text-error">
          {inputError || sim.error}
        </div>
      )}

      {sim.status === 'success' && (
        <div className="mt-6 space-y-6">
          <Headline simulation={sim.result.simulation} years={years} />
          <div className="rounded-lg border border-border bg-surface p-4">
            <p className="mb-2 text-sm text-text-muted">
              Shaded bands: 90% of simulated futures fall in the wide band and 50% in the dark band. White line:
              median. Dashed: money you put in.
            </p>
            <WealthFanChart simulation={sim.result.simulation} />
          </div>
          <StressTestCards scenarios={sim.result.simulation.stress_tests} />
          <Assumptions simulation={sim.result.simulation} />
          <WhatIfChat
            allocations={sim.result.allocations}
            monthlyContribution={sim.result.simulation.monthly_contribution}
            targetAmount={sim.result.simulation.target_amount ?? undefined}
          />
        </div>
      )}
    </div>
  );
}
