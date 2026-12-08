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
import { Card, ErrorBanner, Section, Skeleton, SlowHint } from '../../lib/ui';
import HeadlinesList from './HeadlinesList';
import { TICKER_UNIVERSE, assetClassLabel } from './internal/tickerUniverse';
import { useForecast, useSentiment } from './internal/useMlSignals';
import { pct, signed, signedPct } from './internal/format';
import { REGIMES, volatilityRegime } from './internal/regime';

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
    ml: 'bg-ml/20 text-ml-text',
  };
  return (
    <span title={title} className={`inline-block rounded px-1.5 py-0.5 text-xs font-medium leading-snug ${tones[tone]}`}>
      {children}
    </span>
  );
}

// How long ago the stored score was computed (the daily scoring job refreshes it).
function scoredAgo(days) {
  if (days == null) return null;
  const hours = days * 24;
  if (hours < 1) return 'under an hour ago';
  if (hours < 48) return `${Math.round(hours)} h ago`;
  return `${Math.floor(days)} days ago`;
}

function SentimentSection({ s, state }) {
  if (state === 'loading') return <Skeleton className="h-14" label="Loading" />;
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
        {s.stale ? (
          <Badge tone="warn" title="Older than 3 days: not used as an allocation view">
            stale: scored {scoredAgo(s.age_days)}
          </Badge>
        ) : (
          <span title={s.as_of ? `Scored at ${s.as_of}` : undefined}>scored {scoredAgo(s.age_days)}</span>
        )}
      </div>
    </div>
  );
}

function ForecastSection({ f, state }) {
  if (state === 'loading') return <Skeleton className="h-14" label="Loading" />;
  if (!f) return <p className="text-xs text-text-muted">Forecast unavailable for this asset.</p>;
  const volError = f.volatility_typical_error;
  const regime = volatilityRegime(f);
  return (
    <>
    {f.validated_on_asset === false && (
      <p className="mb-2">
        <Badge tone="warn" title="The models were trained and tested on other assets; no measured error is claimed here until retraining">
          unvalidated for this asset
        </Badge>
      </p>
    )}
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
          {regime && (
            <span className="ml-1">
              <Badge tone={REGIMES[regime].tone} title={REGIMES[regime].hint}>
                {REGIMES[regime].label}
              </Badge>
            </span>
          )}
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
    </>
  );
}

function AssetCard({ meta, sentiment, sentimentState, forecast, forecastState }) {
  const [open, setOpen] = useState(false);
  return (
    <Card className="bg-background/40 p-3">
      <div className="mb-3 flex items-baseline justify-between gap-2">
        <h3 className="text-sm font-semibold text-text-main">{meta.label}</h3>
        <span className="text-xs text-text-muted">
          {assetClassLabel(meta.ticker)} · {meta.ticker}
        </span>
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
    </Card>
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
    <Section
      id="signals"
      title="Market signals"
      category="ml"
      description="What the machine-learning layer sees for each asset, and how far to trust it. These signals inform the allocation; the optimizer (Math) makes the actual decision."
    >

      {forecast.state === 'success' && <ModelBanner model={forecast.data.model} />}
      {forecast.state === 'error' && (
        <ErrorBanner className="mb-3" message={`Forecasts: ${forecast.error}`} onRetry={forecast.reload} />
      )}
      {sentiment.state === 'error' && (
        <ErrorBanner className="mb-3" message={`Sentiment: ${sentiment.error}`} onRetry={sentiment.reload} />
      )}
      <SlowHint active={forecast.state === 'loading' || sentiment.state === 'loading'} />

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
    </Section>
  );
}
