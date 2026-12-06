// frontend/src/modules/portfolio/HeadlinesList.jsx
// NEW FILE (Phase 8)
//
// The scored headlines behind one ticker's sentiment, each with FinBERT's label. Mounted only
// when a card is expanded, so nothing is fetched until the user asks.

import { useHeadlines } from './internal/useMlSignals';
import { signed, timeAgo } from './internal/format';

const LABEL_STYLE = {
  positive: 'bg-success/15 text-success',
  negative: 'bg-error/15 text-error',
  neutral: 'bg-border text-text-muted',
};

export default function HeadlinesList({ ticker }) {
  const { state, data, error, reload } = useHeadlines(ticker, 10);

  if (state === 'loading') {
    return <p className="py-2 text-xs text-text-muted">Loading headlines…</p>;
  }
  if (state === 'error') {
    return (
      <div role="alert" className="py-2 text-xs text-error">
        {error}{' '}
        <button onClick={reload} className="underline hover:text-text-main">
          Retry
        </button>
      </div>
    );
  }
  if (!data || data.count === 0) {
    return <p className="py-2 text-xs text-text-muted">No headlines in the last 30 days.</p>;
  }

  return (
    <ul className="space-y-2 pt-2">
      {data.headlines.map((h) => (
        <li key={h.link} className="flex items-start gap-2 text-xs">
          <span
            className={`mt-0.5 w-16 shrink-0 rounded px-1.5 py-0.5 text-center font-medium ${LABEL_STYLE[h.label] ?? LABEL_STYLE.neutral}`}
            title={`FinBERT score ${signed(h.score)} (P positive minus P negative)`}
          >
            {h.label}
          </span>
          <span className="min-w-0 flex-1">
            <a
              href={h.link}
              target="_blank"
              rel="noopener noreferrer"
              className="text-text-main hover:text-secondary hover:underline"
            >
              {h.title}
            </a>
            <span className="ml-2 text-text-muted">{timeAgo(h.published_at)}</span>
          </span>
        </li>
      ))}
    </ul>
  );
}
