// frontend/src/modules/portfolio/BacktestPanel.jsx
// NEW FILE (Phase 7)
//
// Walk-forward backtest section of the dashboard. Math-tagged (green). Shows the platform's
// allocation next to three naive alternatives on the SAME out-of-sample months, then says in
// plain words whether the differences are statistically real, and lists every caveat.

import BacktestChart from './BacktestChart';
import { useBacktest } from './internal/useBacktest';

const pct = (v, digits = 1) => (v == null ? '-' : `${(v * 100).toFixed(digits)}%`);
const num = (v) => (v == null ? '-' : v.toFixed(2));

const VERDICT_STYLE = {
  better: 'text-success',
  worse: 'text-error',
  indistinguishable: 'text-warning',
};

function MetricsTable({ strategies }) {
  const rows = [
    ['CAGR', (m) => pct(m.cagr)],
    ['Sharpe', (m) => num(m.sharpe)],
    ['Sortino', (m) => num(m.sortino)],
    ['Max drawdown', (m) => pct(m.max_drawdown)],
    ['Volatility', (m) => pct(m.annual_volatility)],
    ['Avg monthly turnover', (m) => pct(m.avg_turnover, 1)],
  ];
  return (
    <div className="overflow-x-auto rounded-lg border border-border">
      <table className="w-full min-w-[34rem] text-sm">
        <thead>
          <tr className="border-b border-border text-left text-text-muted">
            <th className="px-3 py-2 font-medium">Metric</th>
            {strategies.map((s) => (
              <th key={s.id} className={`px-3 py-2 font-medium ${s.is_recommended ? 'text-math' : ''}`}>
                {s.name}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map(([label, fmt]) => (
            <tr key={label} className="border-b border-border last:border-0">
              <td className="px-3 py-2 text-text-muted">{label}</td>
              {strategies.map((s) => (
                <td key={s.id} className={`px-3 py-2 ${s.is_recommended ? 'font-semibold text-text-main' : 'text-text-main'}`}>
                  {fmt(s.metrics)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Comparisons({ comparisons }) {
  return (
    <div className="rounded-lg border border-border bg-surface p-4">
      <h3 className="mb-2 text-sm font-semibold text-text-main">Is the difference real?</h3>
      <ul className="space-y-3">
        {comparisons.map((c) => (
          <li key={c.versus_id} className="text-sm">
            <p className={VERDICT_STYLE[c.verdict]}>{c.summary}</p>
            <p className="text-xs text-text-muted">
              Sharpe difference {c.sharpe_difference >= 0 ? '+' : ''}
              {num(c.sharpe_difference)} (95% interval {num(c.sharpe_ci_low)} to {num(c.sharpe_ci_high)}).
              Return difference {pct(c.annual_return_difference)} a year ({pct(c.annual_return_ci_low)} to{' '}
              {pct(c.annual_return_ci_high)}).
            </p>
          </li>
        ))}
      </ul>
    </div>
  );
}

export default function BacktestPanel() {
  const bt = useBacktest();
  const r = bt.result;

  return (
    <div className="mt-10">
      <div className="mb-1 flex items-center gap-2">
        <h2 className="text-lg font-semibold text-text-main">Historical Backtest</h2>
        <span className="rounded bg-math px-2 py-0.5 text-xs font-medium text-text-main">Math</span>
      </div>
      <p className="mb-4 text-sm text-text-muted">
        Replays how your allocation method would have performed month by month, using only the data
        available at each date, against equal weight, a mean-return optimizer and the Nifty 50.
      </p>

      <button
        onClick={bt.run}
        disabled={bt.status === 'loading'}
        className="rounded-md bg-primary px-4 py-2 text-sm font-medium text-text-main transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-50"
      >
        {bt.status === 'loading' ? 'Running backtest...' : 'Run backtest'}
      </button>
      {bt.status === 'loading' && (
        <p className="mt-2 text-xs text-text-muted">
          The first run downloads about 16 years of prices for eight assets and can take a minute or two.
        </p>
      )}
      {bt.status === 'error' && (
        <p role="alert" className="mt-3 text-sm text-error">
          {bt.error}
        </p>
      )}

      {r && (
        <div className="mt-6 space-y-6">
          <p className="text-sm text-text-muted">
            Tested {r.start_date} to {r.end_date}: {r.n_rebalances} monthly rebalances, risk aversion{' '}
            {r.risk_lambda}, {r.lookback_years}-year estimation window, {r.cost_bps} bps trading cost.
          </p>
          <BacktestChart strategies={r.strategies} />
          <MetricsTable strategies={r.strategies} />
          <Comparisons comparisons={r.comparisons} />
          <div className="rounded-lg border border-border bg-surface p-4">
            <h3 className="mb-2 text-sm font-semibold text-text-main">What this does and does not show</h3>
            <ul className="list-disc space-y-1 pl-5 text-xs text-text-muted">
              {r.notes.map((n) => (
                <li key={n}>{n}</li>
              ))}
            </ul>
          </div>
        </div>
      )}
    </div>
  );
}
