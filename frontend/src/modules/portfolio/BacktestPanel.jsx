// frontend/src/modules/portfolio/BacktestPanel.jsx
// NEW FILE (Phase 7)
//
// Walk-forward backtest section of the dashboard. Math-tagged (green). Shows the platform's
// allocation next to three naive alternatives on the SAME out-of-sample months, then says in
// plain words whether the differences are statistically real, and lists every caveat.

import { Button, Section, ErrorBanner, SlowHint } from '../../lib/ui';
import BacktestChart from './BacktestChart';
import BacktestStudy from './BacktestStudy';
import DrawdownChart from './DrawdownChart';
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
    ['CVaR 95% (daily)', (m) => pct(m.cvar_95_daily, 2)],
    ['Worst full year', (m) => (m.worst_year == null ? '-' : `${pct(m.worst_year_return)} (${m.worst_year})`)],
    ['Longest under water', (m) => `${(m.longest_underwater_days / 21).toFixed(0)} months`],
  ];
  return (
    <div className="overflow-x-auto rounded-lg border border-border">
      <table className="w-full min-w-[56rem] text-sm">
        <thead>
          <tr className="border-b border-border text-left text-text-muted">
            <th className="px-3 py-2 font-medium">Metric</th>
            {strategies.map((s) => (
              <th key={s.id} className={`px-3 py-2 font-medium ${s.is_recommended ? 'text-math-text' : ''}`}>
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

// Every strategy (the platform included) against the naive 1/N portfolio, the standard bar an
// optimizer has to clear (DeMiguel, Garlappi and Uppal, 2009).
function VersusEqualWeight({ rows }) {
  if (!rows?.length) return null;
  return (
    <div className="space-y-2">
      <div>
        <h3 className="text-sm font-semibold text-text-main">Every strategy against equal weight</h3>
        <p className="text-xs text-text-muted">
          Equal weight (1/N) is the bar optimizers most often fail to clear. Differences are strategy minus equal weight,
          with 95% paired block-bootstrap intervals.
        </p>
      </div>
      <div className="overflow-x-auto rounded-lg border border-border">
        <table className="w-full min-w-[44rem] text-sm">
          <thead>
            <tr className="border-b border-border text-left text-text-muted">
              <th className="px-3 py-2 font-medium">Strategy</th>
              <th className="px-3 py-2 font-medium">Sharpe difference [95% interval]</th>
              <th className="px-3 py-2 font-medium">Return difference a year [95% interval]</th>
              <th className="px-3 py-2 font-medium">Verdict</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((c) => (
              <tr key={c.strategy_id} className="border-b border-border last:border-0">
                <td className={`px-3 py-2 ${c.strategy_id === 'platform' ? 'font-semibold text-math-text' : 'text-text-main'}`}>
                  {c.strategy_name}
                </td>
                <td className="px-3 py-2 text-text-main">
                  {c.sharpe_difference >= 0 ? '+' : ''}
                  {num(c.sharpe_difference)} [{num(c.sharpe_ci_low)}, {num(c.sharpe_ci_high)}]
                </td>
                <td className="px-3 py-2 text-text-main">
                  {pct(c.annual_return_difference)} [{pct(c.annual_return_ci_low)}, {pct(c.annual_return_ci_high)}]
                </td>
                <td className={`px-3 py-2 font-medium ${VERDICT_STYLE[c.verdict]}`}>
                  {c.verdict === 'indistinguishable' ? 'no clear difference' : c.verdict}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export default function BacktestPanel() {
  const bt = useBacktest();
  const r = bt.result;

  return (
    <Section id="backtest" title="Historical backtest" category="math" description={"Replays how your allocation method would have performed month by month, using only the data available at each date, against the platform's other optimizers, simple baselines (minimum variance, risk parity, 60/40, equal weight) and the Sensex. Results are in rupees."}>

      <Button onClick={bt.run} loading={bt.status === 'loading'} loadingLabel="Running backtest...">
        Run backtest
      </Button>
      <SlowHint active={bt.status === 'loading'} />
      {bt.status === 'loading' && (
        <p className="mt-2 text-xs text-text-muted">
          The first run downloads about 20 years of prices for sixteen assets and can take up to five minutes; later runs take under a minute.
        </p>
      )}
      {bt.status === 'error' && <ErrorBanner className="mt-3" message={bt.error} onRetry={bt.run} />}

      {r && (
        <div className="mt-6 space-y-6">
          <p className="text-sm text-text-muted">
            Tested {r.start_date} to {r.end_date}: {r.n_rebalances} monthly rebalances, risk aversion{' '}
            {r.risk_lambda}, {r.lookback_years}-year estimation window, {r.cost_bps} bps trading cost.
          </p>
          <BacktestChart strategies={r.strategies} />
          <MetricsTable strategies={r.strategies} />
          <DrawdownChart strategies={r.strategies} />
          <Comparisons comparisons={r.comparisons} />
          <VersusEqualWeight rows={r.versus_equal_weight} />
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
      <div className="mt-8 border-t border-border pt-6">
        <BacktestStudy />
      </div>
    </Section>
  );
}
