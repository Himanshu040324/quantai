// frontend/src/modules/portfolio/ExplainPanel.jsx
// NEW FILE (Phase 6)
//
// "Why was this asset weighted X%?" Gen AI-tagged (purple). The wording may come from the
// language model, but every number comes from the Math layer and was verified server-side;
// when the wording cannot be verified, the plain list of facts is shown instead.

import { useState } from 'react';
import FactsList from './FactsList';
import { TICKER_UNIVERSE } from './internal/tickerUniverse';
import { useExplain } from './internal/useExplain';

const inputClass =
  'mt-1 w-full rounded-md border border-border bg-background px-3 py-2 text-sm text-text-main';

export default function ExplainPanel() {
  const [ticker, setTicker] = useState(TICKER_UNIVERSE[0].ticker);
  const [question, setQuestion] = useState('');
  const explain = useExplain();

  return (
    <div className="mt-10">
      <div className="mb-1 flex items-center gap-2">
        <h2 className="text-lg font-semibold text-text-main">Why this weight?</h2>
        <span className="rounded bg-genai px-2 py-0.5 text-xs font-medium text-text-main">Gen AI</span>
      </div>
      <p className="mb-4 text-sm text-text-muted">
        Ask why an asset got its share of the Black-Litterman allocation. The assistant only words
        results that were already computed; it does not choose the allocation.
      </p>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
        <label className="block text-sm text-text-muted">
          Asset
          <select className={inputClass} value={ticker} onChange={(e) => setTicker(e.target.value)}>
            {TICKER_UNIVERSE.map((t) => (
              <option key={t.ticker} value={t.ticker}>
                {t.label} ({t.ticker})
              </option>
            ))}
          </select>
        </label>
        <label className="block text-sm text-text-muted sm:col-span-2">
          Your question (optional)
          <input
            className={inputClass}
            maxLength={300}
            value={question}
            placeholder="e.g. Why is this so low?"
            onChange={(e) => setQuestion(e.target.value)}
          />
        </label>
      </div>

      <button
        onClick={() => explain.run({ ticker, question })}
        disabled={explain.status === 'loading'}
        className="mt-4 rounded-md bg-primary px-4 py-2 text-sm font-medium text-text-main transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-50"
      >
        {explain.status === 'loading' ? 'Explaining...' : 'Explain'}
      </button>

      {explain.status === 'error' && (
        <div className="mt-4 rounded-md border border-error bg-error/10 px-4 py-3 text-sm text-error">
          {explain.error}
        </div>
      )}

      {explain.status === 'success' && (
        <div className="mt-4 rounded-lg border border-genai bg-surface p-4">
          <p className="text-sm leading-relaxed text-text-main">{explain.data.explanation}</p>
          {explain.data.notice && <p className="mt-2 text-xs text-warning">{explain.data.notice}</p>}
          <FactsList facts={explain.data.facts} />
        </div>
      )}
    </div>
  );
}
