// frontend/src/modules/portfolio/DrawdownChart.jsx
// NEW FILE (Phase 9.3c)
//
// Drawdown and recovery: how far each strategy sat below its previous high at every date, plus
// a table of each one's worst fall and how long it took to climb back. Uses the daily drawdown
// the API samples at month ends, and each strategy's true (daily) maximum drawdown as the depth.

import { useState } from 'react';
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { DASHED, STRATEGY_COLORS, drawdownCurve, mergeCurves, worstDrawdownEpisode } from './internal/backtestStyle';

// Shown by default: the platform, the naive 1/N baseline it is tested against, and the market.
const DEFAULT_VISIBLE = ['platform', 'equal', 'benchmark'];

const pct = (v) => `${(v * 100).toFixed(1)}%`;

function DrawdownTooltip({ active, payload, label, names }) {
  if (!active || !payload?.length) return null;
  return (
    <div className="rounded-md border border-border bg-surface px-3 py-2 text-sm shadow-lg">
      <p className="mb-1 text-text-main">{label}</p>
      {[...payload]
        .sort((a, b) => a.value - b.value)
        .map((p) => (
          <p key={p.dataKey} className="flex items-center gap-2 text-text-main">
            <span className="inline-block h-0.5 w-3" style={{ backgroundColor: p.color }} aria-hidden />
            {names[p.dataKey]}: {pct(p.value)}
          </p>
        ))}
    </div>
  );
}

function RecoveryTable({ strategies }) {
  return (
    <div className="overflow-x-auto rounded-lg border border-border">
      <table className="w-full min-w-[40rem] text-sm">
        <thead>
          <tr className="border-b border-border text-left text-text-muted">
            <th className="px-3 py-2 font-medium">Strategy</th>
            <th className="px-3 py-2 font-medium">Worst fall</th>
            <th className="px-3 py-2 font-medium">Peak to bottom</th>
            <th className="px-3 py-2 font-medium">Time falling</th>
            <th className="px-3 py-2 font-medium">Time to recover</th>
          </tr>
        </thead>
        <tbody>
          {strategies.map((s) => {
            const e = worstDrawdownEpisode(s.curve);
            return (
              <tr key={s.id} className="border-b border-border last:border-0">
                <td className={`px-3 py-2 ${s.is_recommended ? 'font-semibold text-math-text' : 'text-text-main'}`}>
                  {s.name}
                </td>
                {e ? (
                  <>
                    <td className="px-3 py-2 text-text-main">{pct(s.metrics.max_drawdown)}</td>
                    <td className="px-3 py-2 text-text-muted">
                      {e.peakDate} to {e.troughDate}
                    </td>
                    <td className="px-3 py-2 text-text-main">{e.monthsDown} months</td>
                    <td className="px-3 py-2 text-text-main">
                      {e.monthsToRecover == null ? 'not yet recovered' : `${e.monthsToRecover} months (${e.recoveryDate})`}
                    </td>
                  </>
                ) : (
                  <td colSpan={4} className="px-3 py-2 text-text-muted">
                    never fell below a previous high
                  </td>
                )}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

export default function DrawdownChart({ strategies }) {
  const [visible, setVisible] = useState(() => new Set(DEFAULT_VISIBLE));
  const names = Object.fromEntries(strategies.map((s) => [s.id, s.name]));
  const shown = strategies.filter((s) => visible.has(s.id));
  const data = mergeCurves(shown, (s) => drawdownCurve(s.curve));

  const toggle = (id) =>
    setVisible((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });

  return (
    <div className="space-y-3">
      <div>
        <h3 className="text-sm font-semibold text-text-main">Drawdown and recovery</h3>
        <p className="text-xs text-text-muted">
          How far below its previous high each strategy was on every date (0% = at a new high). Pick the strategies to
          compare.
        </p>
      </div>
      <div className="flex flex-wrap gap-2" role="group" aria-label="Strategies shown in the drawdown chart">
        {strategies.map((s) => (
          <button
            key={s.id}
            type="button"
            aria-pressed={visible.has(s.id)}
            onClick={() => toggle(s.id)}
            className={`flex items-center gap-2 rounded-full border px-3 py-1 text-xs transition-colors ${
              visible.has(s.id)
                ? 'border-text-muted bg-surface-raised text-text-main'
                : 'border-border text-text-muted hover:text-text-main'
            }`}
          >
            <span className="inline-block h-0.5 w-3" style={{ backgroundColor: STRATEGY_COLORS[s.id] }} aria-hidden />
            {s.name}
          </button>
        ))}
      </div>
      <div className="h-72 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data} margin={{ top: 10, right: 20, bottom: 10, left: 0 }}>
            <CartesianGrid stroke="var(--color-border)" strokeDasharray="3 3" vertical={false} />
            <XAxis dataKey="date" tickFormatter={(d) => d.slice(0, 4)} minTickGap={40} stroke="var(--color-text-muted)" />
            <YAxis
              domain={['auto', 0]}
              tickFormatter={(v) => `${(v * 100).toFixed(0)}%`}
              stroke="var(--color-text-muted)"
              width={50}
            />
            <ReferenceLine y={0} stroke="var(--color-text-muted)" />
            <Tooltip content={<DrawdownTooltip names={names} />} />
            <Legend formatter={(id) => names[id]} />
            {shown.map((s) => (
              <Line
                key={s.id}
                dataKey={s.id}
                stroke={STRATEGY_COLORS[s.id]}
                strokeWidth={s.is_recommended ? 2.5 : 1.5}
                strokeDasharray={DASHED.has(s.id) ? '5 4' : undefined}
                dot={false}
                isAnimationActive={false}
              />
            ))}
          </LineChart>
        </ResponsiveContainer>
      </div>
      <RecoveryTable strategies={strategies} />
    </div>
  );
}
