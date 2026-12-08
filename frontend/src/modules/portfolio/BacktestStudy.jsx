// frontend/src/modules/portfolio/BacktestStudy.jsx
// NEW FILE (Phase 9.3c)
//
// The saved sensitivity, ablation and robustness study (reports/backtest_study.json). Each row
// replays the platform and equal weight on identical dates with ONE setting changed, and the
// differences carry paired block-bootstrap 95% intervals. Pure presentation of the report: the
// same numbers the README quotes.

import { ErrorBanner, Skeleton } from '../../lib/ui';
import { useBacktestStudy } from './internal/useBacktestStudy';

const pct = (v, digits = 1) => (v == null ? '-' : `${(v * 100).toFixed(digits)}%`);
const signedPts = (v) => `${v >= 0 ? '+' : ''}${(v * 100).toFixed(1)}`;
const num = (v) => (v == null ? '-' : v.toFixed(2));
const signedNum = (v) => `${v >= 0 ? '+' : ''}${v.toFixed(2)}`;

// Verdicts are text first; colour only reinforces them.
const VERDICT = {
  'platform better': { label: 'better', cls: 'text-success' },
  'platform worse': { label: 'worse', cls: 'text-error' },
  indistinguishable: { label: 'no clear difference', cls: 'text-text-muted' },
};

function Verdict({ test, format }) {
  if (!test) return <span className="text-text-muted">-</span>;
  const v = VERDICT[test.verdict] ?? { label: test.verdict, cls: 'text-text-muted' };
  const [lo, hi] = test.ci95;
  return (
    <span>
      <span className={`font-medium ${v.cls}`}>{v.label}</span>
      <span className="block text-xs text-text-muted">
        {format(test.difference)} [{format(lo)}, {format(hi)}]
      </span>
    </span>
  );
}

const Th = ({ children, className = '' }) => <th className={`px-3 py-2 font-medium ${className}`}>{children}</th>;
const Td = ({ children, className = '' }) => <td className={`px-3 py-2 align-top ${className}`}>{children}</td>;

function VariantsTable({ variants }) {
  return (
    <div className="overflow-x-auto rounded-lg border border-border">
      <table className="w-full min-w-[60rem] text-sm">
        <thead>
          <tr className="border-b border-border text-left text-text-muted">
            <Th>Setting changed</Th>
            <Th>Platform CAGR / Sharpe / max DD</Th>
            <Th>Equal weight CAGR / Sharpe / max DD</Th>
            <Th>Sharpe vs equal weight</Th>
            <Th>Max drawdown vs equal weight (pts)</Th>
            <Th>Daily CVaR 95% vs equal weight (pts)</Th>
          </tr>
        </thead>
        <tbody>
          {variants.map((row) => {
            const v = row.variant;
            const p = row.platform;
            const e = row.equal_weight;
            const cmp = row.platform_vs_equal;
            const production = v.id === 'production';
            return (
              <tr key={v.id} className={`border-b border-border last:border-0 ${production ? 'bg-surface-raised' : ''}`}>
                <Td>
                  <span className="block text-xs uppercase tracking-wide text-text-muted">{v.group}</span>
                  <span className={production ? 'font-semibold text-math-text' : 'text-text-main'}>{v.label}</span>
                  {v.notes && <span className="block max-w-xs text-xs text-text-muted">{v.notes}</span>}
                </Td>
                <Td className="text-text-main">
                  {pct(p.cagr)} / {num(p.sharpe)} / {pct(p.max_drawdown)}
                </Td>
                <Td className="text-text-main">
                  {pct(e.cagr)} / {num(e.sharpe)} / {pct(e.max_drawdown)}
                </Td>
                <Td>
                  <Verdict test={cmp.sharpe} format={signedNum} />
                </Td>
                <Td>
                  <Verdict test={cmp.max_drawdown} format={signedPts} />
                </Td>
                <Td>
                  <Verdict test={cmp.cvar_95_daily} format={(x) => `${x >= 0 ? '+' : ''}${(x * 100).toFixed(2)}`} />
                </Td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function PeriodsTable({ periods }) {
  return (
    <div className="overflow-x-auto rounded-lg border border-border">
      <table className="w-full min-w-[52rem] text-sm">
        <thead>
          <tr className="border-b border-border text-left text-text-muted">
            <Th>Period</Th>
            <Th>Platform return / max DD</Th>
            <Th>Equal weight return / max DD</Th>
            <Th>Sharpe vs equal weight</Th>
            <Th>Max drawdown vs equal weight (pts)</Th>
          </tr>
        </thead>
        <tbody>
          {periods.map((r) => (
            <tr key={r.period} className="border-b border-border last:border-0">
              <Td>
                <span className="text-text-main">{r.period}</span>
                <span className="block text-xs text-text-muted">
                  {r.start} to {r.end}
                  {r.status ? ` · ${r.status}` : ''}
                </span>
              </Td>
              <Td className="text-text-main">
                {pct(r.platform.total_return)} / {pct(r.platform.max_drawdown)}
              </Td>
              <Td className="text-text-main">
                {pct(r.equal_weight.total_return)} / {pct(r.equal_weight.max_drawdown)}
              </Td>
              <Td>
                <Verdict test={r.platform_vs_equal.sharpe} format={signedNum} />
              </Td>
              <Td>
                <Verdict test={r.platform_vs_equal.max_drawdown} format={signedPts} />
              </Td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function countVerdicts(variants, key) {
  return variants.filter((r) => r.platform_vs_equal[key]?.verdict === 'platform better').length;
}

export default function BacktestStudy() {
  const { state, data: study, error, reload } = useBacktestStudy();

  if (state === 'loading' || state === 'idle') return <Skeleton className="h-40 w-full" label="Loading the robustness study" />;
  if (state === 'error' || !study) return <ErrorBanner message={error} onRetry={reload} />;

  const variants = study.variants;
  const periods = [
    ...study.sub_periods,
    { ...study.holdout, period: `${study.holdout.start.slice(0, 4)} onward (after the settings were fixed)` },
  ];
  const ddWins = countVerdicts(variants, 'max_drawdown');
  const sharpeWins = countVerdicts(variants, 'sharpe');

  return (
    <div className="space-y-6">
      <div className="rounded-lg border border-border bg-surface p-4">
        <h3 className="mb-1 text-sm font-semibold text-text-main">Robustness study: does the result survive other settings?</h3>
        <p className="text-sm text-text-muted">
          The same walk-forward test re-run {variants.length} times, each time changing one setting, always against
          equal weight on identical dates. The platform has a significantly smaller maximum drawdown in {ddWins} of{' '}
          {variants.length} variants and a significantly higher Sharpe ratio in {sharpeWins} of {variants.length}. Its
          reliable advantage is lower drawdown and tail loss, not higher risk-adjusted return.
        </p>
        <p className="mt-1 text-xs text-text-muted">
          Precomputed offline ({study.generated_at.slice(0, 10)}); brackets are 95% paired block-bootstrap intervals,
          and a difference counts only when its interval excludes zero. Positive drawdown and CVaR differences mean the
          platform lost less.
        </p>
      </div>

      <VariantsTable variants={variants} />

      <div>
        <h3 className="mb-1 text-sm font-semibold text-text-main">Crisis windows and the most recent period</h3>
        <p className="mb-2 text-xs text-text-muted">
          Production settings, sliced by date. The {study.holdout.start.slice(0, 4)}+ period was not used to pick any
          setting, but it was seen before this study was written, so it is not an untouched holdout.
        </p>
        <PeriodsTable periods={periods} />
      </div>

      {study.write_up_notes?.length > 0 && (
        <ul className="list-disc space-y-1 pl-5 text-xs text-text-muted">
          {study.write_up_notes.map((n) => (
            <li key={n}>{n}</li>
          ))}
        </ul>
      )}
    </div>
  );
}
