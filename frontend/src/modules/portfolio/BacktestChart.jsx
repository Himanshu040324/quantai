// frontend/src/modules/portfolio/BacktestChart.jsx
// NEW FILE (Phase 7)
//
// Growth of 100 over the walk-forward test, one line per strategy (log scale, so equal
// percentage moves look equal). Pure presentation: every point comes from the API response.

import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { DASHED, STRATEGY_COLORS, mergeCurves } from './internal/backtestStyle';

function CurveTooltip({ active, payload, label, names }) {
  if (!active || !payload?.length) return null;
  return (
    <div className="rounded-md border border-border bg-surface px-3 py-2 text-sm shadow-lg">
      <p className="mb-1 text-text-main">{label}</p>
      {payload.map((p) => (
        <p key={p.dataKey} style={{ color: p.color }}>
          {names[p.dataKey]}: {p.value.toFixed(0)}
        </p>
      ))}
    </div>
  );
}

export default function BacktestChart({ strategies }) {
  const data = mergeCurves(strategies);
  const names = Object.fromEntries(strategies.map((s) => [s.id, s.name]));

  return (
    <div className="h-80 w-full sm:h-96">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data} margin={{ top: 10, right: 20, bottom: 10, left: 0 }}>
          <CartesianGrid stroke="var(--color-border)" strokeDasharray="3 3" />
          <XAxis
            dataKey="date"
            tickFormatter={(d) => d.slice(0, 4)}
            minTickGap={40}
            stroke="var(--color-text-muted)"
          />
          <YAxis
            scale="log"
            domain={['auto', 'auto']}
            tickFormatter={(v) => v.toFixed(0)}
            stroke="var(--color-text-muted)"
            width={50}
          />
          <Tooltip content={<CurveTooltip names={names} />} />
          <Legend formatter={(id) => names[id]} />
          {strategies.map((s) => (
            <Line
              key={s.id}
              dataKey={s.id}
              stroke={STRATEGY_COLORS[s.id]}
              strokeWidth={s.is_recommended ? 3 : 1.75}
              strokeDasharray={DASHED.has(s.id) ? '5 4' : undefined}
              dot={false}
              isAnimationActive={false}
            />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
