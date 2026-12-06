// frontend/src/modules/portfolio/MlSignalsPanel.jsx
// NEW FILE (Phase 8)
//
// "Market signals": what the ML layer says, per asset, and how much to trust it.
//  - Sentiment: FinBERT over the last 30 days of headlines (a Black-Litterman view input).
//  - Volatility forecast: XGBoost, shown with its measured out-of-sample error.
//  - Expected return: shown exactly as the model reports it. When the model has no demonstrated
//    skill, the figure is the historical average and is labelled so, never presented as a prediction.
// Sentiment and forecast load independently: one failing does not hide the other.

import { useState } from 'react';
import HeadlinesList from './HeadlinesList';
import { TICKER_UNIVERSE } from './internal/tickerUniverse';
import { useForecast, useSentiment } from './internal/useMlSignals';
import { pct, signed, signedPct } from './internal/format';

function SentimentBar({ score }) {
  const width = `${Math.min(Math.abs(score), 1) * 50}%`;
  return (
    <div
      role="img"
      aria-label={`Sentiment ${signed(score)} on a scale from -1 to +1`}
      className="relative h-2 rounded bg-border"
    >
      <div className="absolute inset-y-0 left-1/2 w-px bg-text-muted" />
      <div
        className={`absolute inset-y-0 rounded ${score >= 0 ? 'left-1/2 bg-success' : 'right-1/2 bg-error'}`}
        style={{ width }}
      />
    </div>
  );
}

function Badge({ tone, children, title }) {
  const tones = {
    warn: 'bg-warning/15 text-warning',
    muted: 'bg-border text-text-muted',
    ml: 'bg-ml/20 text-ml',
  };
  return (
    <span title={title} className={`rounded px-1.5 py-0.5 text-xs font-medium ${tones[tone]}`}>
      {children}
    </span>
  );
}

function SentimentSection({ s, state }) {
  if (state === 'loading') return <div className="h-14 animate-pulse rounded bg-border/60" aria-busy="true" />;
  if (!s) return <p className="text-xs text-text-muted">No sentiment stored for this asset.</p>;
  if (s.score == null) return <p className="text-xs text-text-muted">No headlines in the last 30 days.</p>;
  return (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between text-sm">
        <span className="text-text-muted">Sentiment</span>
        <span className="font-medium text-text-main">{signed(s.score)}</span>
      </div>
      <SentimentBar score={s.score} />
      <div className="flex flex-wrap items-center gap-1.5 text-xs text-text-muted">
        <span>
          {s.n_headlines} headlines ({s.n_positive} positive, {s.n_neutral} neutral, {s.n_negative} negative)
        </span>
        {s.low_sample && (
          <Badge tone="warn" title="Too few headlines for the score to be reliable">
            low sample
          </Badge>
        )}
        {s.stale && (
          <Badge tone="warn" title="Older than 3 days: not used as an allocation view">
            stale {Math.floor(s.age_days)}d
          </Badge>
        )}
      </div>
    </div>
  );
}

function ForecastSection({ f, state }) {
  if (state === 'loading') return <div className="h-14 animate-pulse rounded bg-border/60" aria-busy="true" />;
  if (!f) return <p className="text-xs text-text-muted">Forecast unavailable for this asset.</p>;
  const volError = f.volatility_typical_error;
  return (
    <dl className="grid grid-cols-2 gap-3 text-sm">
      <div>
        <dt className="text-xs text-text-muted">Volatility (annual)</dt>
        <dd className="font-medium text-text-main">
          {pct(f.volatility_annualised)}
          {volError != null && <span className="ml-1 text-xs font-normal text-text-muted">±{pct(volError)}</span>}
        </dd>
        <dd className="mt-0.5">
          <Badge tone={f.volatility_source === 'xgboost' ? 'ml' : 'muted'}>
            {f.volatility_source === 'xgboost' ? 'XGBoost' : 'last observed'}
          </Badge>
        </dd>
      </div>
      <div>
        <dt className="text-xs text-text-muted">Expected 20-day return</dt>
        <dd className="font-medium text-text-main">{signedPct(f.expected_return_20d)}</dd>
        <dd className="mt-0.5">
          {f.return_source === 'prior_mean' ? (
            <Badge tone="muted" title="The model showed no skill over this simple average, so no prediction is claimed">
              historical average, not a prediction
            </Badge>
          ) : (
            <Badge tone="ml">model forecast</Badge>
          )}
        </dd>
      </div>
    </dl>
  );
}

function AssetCard({ meta, sentiment, sentimentState, forecast, forecastState }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="rounded-lg border border-border bg-background/40 p-3">
      <div className="mb-3 flex items-baseline justify-between gap-2">
        <h3 className="text-sm font-semibold text-text-main">{meta.label}</h3>
        <span className="text-xs text-text-muted">{meta.ticker}</span>
      </div>
      <div className="space-y-4">
        <SentimentSection s={sentiment} state={sentimentState} />
        <ForecastSection f={forecast} state={forecastState} />
      </div>
      {sentiment && sentiment.score != null && (
        <div className="mt-3 border-t border-border pt-2">
          <button
            onClick={() => setOpen((o) => !o)}
            aria-expanded={open}
            className="text-xs text-secondary hover:underline"
          >
            {open ? 'Hide headlines' : 'Show headlines'}
          </button>
          {open && <HeadlinesList ticker={meta.ticker} />}
        </div>
      )}
    </div>
  );
}

function ModelBanner({ model }) {
  const items = [];
  if (!model.meta_has_skill) {
    items.push(
      'Return forecasting showed no skill beyond the historical average (out-of-sample), so the expected return shown is that average, not a prediction.'
    );
  }
  if (model.xgb_vol_beats_persistence) {
    const err = model.xgb_vol_typical_error;
    items.push(
      `Volatility is forecast by XGBoost and beat the "tomorrow looks like today" baseline across repeated walk-forward tests${
        err != null ? ` (typical error ±${pct(err)} of annualised volatility)` : ''
      }.`
    );
  }
  return (
    <ul className="mb-4 list-disc space-y-1 rounded-lg border border-border bg-surface p-3 pl-7 text-xs text-text-muted">
      {items.map((t) => (
        <li key={t}>{t}</li>
      ))}
    </ul>
  );
}

export default function MlSignalsPanel() {
  const sentiment = useSentiment();
  const forecast = useForecast();

  const sentimentByTicker = Object.fromEntries((sentiment.data?.results ?? []).map((r) => [r.ticker, r]));
  const forecastByTicker = Object.fromEntries(
    (forecast.data?.results ?? []).filter((r) => r.status === 'ok').map((r) => [r.ticker, r.forecast])
  );

  return (
    <div className="mt-10">
      <div className="mb-1 flex items-center gap-2">
        <h2 className="text-lg font-semibold text-text-main">Market Signals</h2>
        <span className="rounded bg-ml px-2 py-0.5 text-xs font-medium text-text-main">ML</span>
      </div>
      <p className="mb-4 text-sm text-text-muted">
        What the machine-learning layer sees for each asset, and how far to trust it. These signals inform the
        allocation; the optimizer (Math) makes the actual decision.
      </p>

      {forecast.state === 'success' && <ModelBanner model={forecast.data.model} />}
      {forecast.state === 'error' && (
        <p role="alert" className="mb-3 text-sm text-error">
          Forecasts: {forecast.error}{' '}
          <button onClick={forecast.reload} className="underline hover:text-text-main">
            Retry
          </button>
        </p>
      )}
      {sentiment.state === 'error' && (
        <p role="alert" className="mb-3 text-sm text-error">
          Sentiment: {sentiment.error}{' '}
          <button onClick={sentiment.reload} className="underline hover:text-text-main">
            Retry
          </button>
        </p>
      )}
      {forecast.state === 'loading' && (
        <p className="mb-3 text-xs text-text-muted">
          Loading forecasts… the first request can take up to a minute while the service wakes up.
        </p>
      )}

      <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
        {TICKER_UNIVERSE.map((meta) => (
          <AssetCard
            key={meta.ticker}
            meta={meta}
            sentiment={sentimentByTicker[meta.ticker]}
            sentimentState={sentiment.state}
            forecast={forecastByTicker[meta.ticker]}
            forecastState={forecast.state}
          />
        ))}
      </div>
    </div>
  );
}
