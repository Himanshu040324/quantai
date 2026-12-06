// frontend/src/modules/portfolio/FundamentalsCard.jsx
// NEW FILE (Phase 8)
//
// Vendor fundamentals for the ticker selected in the price chart. Every field can be missing
// (ETFs have no P/E); a missing value shows a dash, never a fabricated zero.

import { useFundamentals } from './internal/useMlSignals';
import { compactMoney, pct } from './internal/format';

function Item({ label, value }) {
  return (
    <div>
      <dt className="text-xs text-text-muted">{label}</dt>
      <dd className="text-sm font-medium text-text-main">{value}</dd>
    </div>
  );
}

export default function FundamentalsCard({ ticker }) {
  const { state, data, error, reload } = useFundamentals(ticker);

  return (
    <div className="mt-4 border-t border-border pt-3">
      <h3 className="mb-2 text-sm font-semibold text-text-main">Fundamentals</h3>
      {state === 'loading' && (
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-5" aria-busy="true">
          {[0, 1, 2, 3, 4].map((i) => (
            <div key={i} className="h-9 animate-pulse rounded bg-border/60" />
          ))}
        </div>
      )}
      {state === 'error' && (
        <p role="alert" className="text-xs text-error">
          {error}{' '}
          <button onClick={reload} className="underline hover:text-text-main">
            Retry
          </button>
        </p>
      )}
      {state === 'success' && data && (
        <>
          <dl className="grid grid-cols-2 gap-3 sm:grid-cols-5">
            <Item label="Sector" value={data.data.sector ?? '-'} />
            <Item label="Market cap" value={compactMoney(data.data.market_cap, ticker)} />
            <Item label="P/E (trailing)" value={data.data.pe_ratio == null ? '-' : data.data.pe_ratio.toFixed(1)} />
            <Item label="P/E (forward)" value={data.data.forward_pe == null ? '-' : data.data.forward_pe.toFixed(1)} />
            <Item label="Earnings growth" value={pct(data.data.earnings_growth)} />
          </dl>
          <p className="mt-2 text-xs text-text-muted">
            Descriptive only: fundamentals are not an input to the allocation. A dash means the data vendor
            does not report that figure for this security.
          </p>
        </>
      )}
    </div>
  );
}
