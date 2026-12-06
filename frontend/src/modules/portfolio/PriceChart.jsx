// frontend/src/modules/portfolio/PriceChart.jsx
// NEW FILE

import { useState } from 'react';
import { Area, ComposedChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from 'recharts';
import { AXIS_PROPS, CHART, Card, ErrorBanner, Section, Skeleton, SlowHint, TOOLTIP_STYLE } from '../../lib/ui';
import { TICKER_UNIVERSE } from './internal/tickerUniverse';
import { useOhlcv } from './internal/useOhlcv';
import { useForecast } from './internal/useMlSignals';
import { outlookRows } from './internal/regime';
import FundamentalsCard from './FundamentalsCard';

function formatDate(isoDate) {
  return new Date(isoDate).toLocaleDateString(undefined, { month: 'short', day: 'numeric' });
}

export default function PriceChart() {
  const [selectedTicker, setSelectedTicker] = useState(TICKER_UNIVERSE[0].ticker);
  const { bars, source, status, errorMessage } = useOhlcv(selectedTicker, 1);

  const forecast = useForecast();

  const history = bars.map((bar) => ({
    date: bar.date,
    displayDate: formatDate(bar.date),
    close: bar.close,
  }));

  // 20-day outlook cone from the last close, only when this asset's forecast loaded.
  const tickerForecast = forecast.data?.results?.find((r) => r.ticker === selectedTicker && r.status === 'ok')?.forecast;
  const last = history[history.length - 1];
  const outlook = tickerForecast && last ? outlookRows(last.date, last.close, tickerForecast) : [];
  const chartData = [
    ...history.slice(0, -1),
    // The last real point also starts the cone, so the band joins the line without a gap.
    ...(last ? [{ ...last, mid: last.close, band: [last.close, last.close] }] : []),
    ...outlook.map((o) => ({ ...o, displayDate: formatDate(o.date) })),
  ];

  return (
    <Section
      id="markets"
      title="Markets"
      description="Daily prices for the eight assets in the universe, with the fundamentals the data vendor reports."
    >
    <Card>
      <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-base font-medium text-text-main">Price history</h3>

        <div className="flex items-center gap-3">
          {status === 'success' && (
            <span
              className={`rounded-full px-2 py-0.5 text-xs font-medium ${
                source === 'cache' ? 'bg-secondary/20 text-secondary' : 'bg-math/20 text-math-text'
              }`}
            >
              {source === 'cache' ? 'From cache' : 'Live fetch'}
            </span>
          )}
          <select
            aria-label="Asset"
            value={selectedTicker}
            onChange={(e) => setSelectedTicker(e.target.value)}
            className="rounded-md border border-border bg-background px-3 py-1.5 text-sm text-text-main focus:border-secondary focus:outline-none"
          >
            {TICKER_UNIVERSE.map((t) => (
              <option key={t.ticker} value={t.ticker}>
                {t.label} ({t.ticker})
              </option>
            ))}
          </select>
        </div>
      </div>

      {status === 'loading' && (
        <>
          <Skeleton className="h-70 w-full" label="Loading price data" />
          <SlowHint active />
        </>
      )}

      {status === 'error' && (
        <ErrorBanner message={errorMessage} onRetry={() => window.location.reload()} />
      )}

      {status === 'success' && chartData.length === 0 && (
        <div className="flex h-70 items-center justify-center text-sm text-text-muted">
          No price data available for this ticker.
        </div>
      )}

      {status === 'success' && chartData.length > 0 && (
        <ResponsiveContainer width="100%" height={280}>
          <ComposedChart data={chartData}>
            <CartesianGrid strokeDasharray="3 3" stroke={CHART.grid} />
            <XAxis dataKey="displayDate" {...AXIS_PROPS} minTickGap={32} />
            <YAxis {...AXIS_PROPS} domain={['auto', 'auto']} width={48} />
            <Tooltip
              contentStyle={TOOLTIP_STYLE}
              labelFormatter={(label, payload) => payload?.[0]?.payload?.date || label}
              formatter={(value, name) =>
                name === 'band'
                  ? [`${value[0].toFixed(2)} to ${value[1].toFixed(2)}`, '95% range']
                  : [value.toFixed(2), name === 'mid' ? 'Central path' : 'Close']
              }
            />
            {outlook.length > 0 && (
              <Area type="monotone" dataKey="band" stroke="none" fill="var(--color-ml)" fillOpacity={0.18} isAnimationActive={false} />
            )}
            {outlook.length > 0 && (
              <Line type="monotone" dataKey="mid" stroke="var(--color-ml-text)" strokeDasharray="4 3" strokeWidth={1.5} dot={false} isAnimationActive={false} />
            )}
            <Line type="monotone" dataKey="close" stroke={CHART.line} strokeWidth={2} dot={false} />
          </ComposedChart>
        </ResponsiveContainer>
      )}

      <p className="mt-2 text-xs text-text-muted">
        1-year daily close price, served from QuantAI's cached market data pipeline.
        {outlook.length > 0 && (
          <>
            {' '}
            The shaded cone is the model's 95% range for the next 20 trading days
            {tickerForecast.return_source === 'prior_mean'
              ? '. Its centre line is a historical average, not a prediction: read the width, not the direction.'
              : '.'}
          </>
        )}
      </p>

      <FundamentalsCard ticker={selectedTicker} />
    </Card>
    </Section>
  );
}