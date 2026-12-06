// frontend/src/modules/portfolio/WealthFanChart.jsx
// NEW FILE (Phase 5)
//
// Fan chart of simulated wealth over the horizon: outer band = 5th-95th percentile,
// inner band = 25th-75th, line = median. Dashed lines mark the total money put in
// and (if set) the goal. Pure presentation; every number comes from the API response.

import {
  Area,
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { formatMoney } from './internal/money';

const compact = (minor) => {
  const major = minor / 100;
  if (major >= 1e7) return `${(major / 1e7).toFixed(1)}Cr`;
  if (major >= 1e5) return `${(major / 1e5).toFixed(1)}L`;
  if (major >= 1e3) return `${(major / 1e3).toFixed(0)}K`;
  return String(Math.round(major));
};

function FanTooltip({ active, payload }) {
  if (!active || !payload?.length) return null;
  const row = payload[0].payload;
  return (
    <div className="rounded-md border border-border bg-surface px-3 py-2 text-sm shadow-lg">
      <p className="mb-1 text-text-main">Year {row.year.toFixed(1)}</p>
      <p className="text-text-muted">95th percentile: {formatMoney(row.p95)}</p>
      <p className="text-text-muted">75th percentile: {formatMoney(row.p75)}</p>
      <p className="text-text-main">Median: {formatMoney(row.p50)}</p>
      <p className="text-text-muted">25th percentile: {formatMoney(row.p25)}</p>
      <p className="text-text-muted">5th percentile: {formatMoney(row.p5)}</p>
      <p className="mt-1 text-text-muted">Money invested: {formatMoney(row.invested)}</p>
    </div>
  );
}

export default function WealthFanChart({ simulation }) {
  const { bands, initial_amount: initial, monthly_contribution: monthly, target_amount: target } =
    simulation;

  const data = bands.map((b) => ({
    ...b,
    year: b.month / 12,
    outer: [b.p5, b.p95],
    inner: [b.p25, b.p75],
    invested: initial + monthly * b.month,
  }));

  return (
    <div className="h-96 w-full">
      <ResponsiveContainer width="100%" height="100%">
        <ComposedChart data={data} margin={{ top: 10, right: 20, bottom: 10, left: 10 }}>
          <CartesianGrid stroke="var(--color-border)" strokeDasharray="3 3" />
          <XAxis
            dataKey="year"
            type="number"
            domain={[0, 'dataMax']}
            tickFormatter={(y) => `${Math.round(y)}y`}
            stroke="var(--color-text-muted)"
          />
          <YAxis tickFormatter={compact} stroke="var(--color-text-muted)" width={60} />
          <Tooltip content={<FanTooltip />} />
          <Area dataKey="outer" stroke="none" fill="var(--color-math)" fillOpacity={0.18} isAnimationActive={false} />
          <Area dataKey="inner" stroke="none" fill="var(--color-math)" fillOpacity={0.32} isAnimationActive={false} />
          <Line dataKey="p50" stroke="var(--color-text-main)" strokeWidth={2} dot={false} isAnimationActive={false} />
          <Line
            dataKey="invested"
            stroke="var(--color-text-muted)"
            strokeDasharray="5 5"
            dot={false}
            isAnimationActive={false}
          />
          {target != null && (
            <ReferenceLine y={target} stroke="var(--color-warning)" strokeDasharray="6 4" />
          )}
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  );
}
