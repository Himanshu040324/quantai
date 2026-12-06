// frontend/src/modules/portfolio/ExplainPanel.jsx
// NEW FILE (Phase 6)
//
// "Why was this asset weighted X%?" Gen AI-tagged (purple). The wording may come from the
// language model, but every number comes from the Math layer and was verified server-side;
// when the wording cannot be verified, the plain list of facts is shown instead.

import { Button, Card, Section, ErrorBanner, Field, SlowHint, inputClass } from '../../lib/ui';
import { useState } from 'react';
import FactsList from './FactsList';
import { TICKER_UNIVERSE } from './internal/tickerUniverse';
import { useExplain } from './internal/useExplain';

export default function ExplainPanel() {
  const [ticker, setTicker] = useState(TICKER_UNIVERSE[0].ticker);
  const [question, setQuestion] = useState('');
  const explain = useExplain();

  return (
    <Section id="explain" title="Why this weight?" category="genai" description={"Ask why an asset got its share of the Black-Litterman allocation. The assistant only words results that were already computed; it does not choose the allocation."}>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
        <Field label="Asset">
          <select className={inputClass} value={ticker} onChange={(e) => setTicker(e.target.value)}>
            {TICKER_UNIVERSE.map((t) => (
              <option key={t.ticker} value={t.ticker}>
                {t.label} ({t.ticker})
              </option>
            ))}
          </select>
        </Field>
        <Field label="Your question (optional)" className="sm:col-span-2">
          <input
            className={inputClass}
            maxLength={300}
            value={question}
            placeholder="e.g. Why is this so low?"
            onChange={(e) => setQuestion(e.target.value)}
          />
        </Field>
      </div>

      <Button
        className="mt-4"
        onClick={() => explain.run({ ticker, question })}
        loading={explain.status === 'loading'}
        loadingLabel="Explaining..."
      >
        Explain
      </Button>
      <SlowHint active={explain.status === 'loading'} />

      {explain.status === 'error' && (
        <ErrorBanner className="mt-4" message={explain.error} onRetry={() => explain.run({ ticker, question })} />
      )}

      {explain.status === 'success' && (
        <Card accent="genai" className="mt-4">
          <p className="text-sm leading-relaxed text-text-main">{explain.data.explanation}</p>
          {explain.data.notice && <p className="mt-2 text-xs text-warning">{explain.data.notice}</p>}
          <FactsList facts={explain.data.facts} />
        </Card>
      )}
    </Section>
  );
}
