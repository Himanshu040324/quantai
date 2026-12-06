// frontend/src/modules/portfolio/BlackLittermanDetails.jsx
// NEW FILE (Phase 4.8)
//
// Explains what the Black-Litterman allocation did differently and why:
// which sentiment/forecast views were used, how they moved expected returns,
// and how each weight shifted versus the same model with no views.
// Pure presentation: every number comes from the API response.

const pct = (x, digits = 1) => `${(x * 100).toFixed(digits)}%`;
const signedPct = (x, digits = 1) => `${x >= 0 ? '+' : ''}${(x * 100).toFixed(digits)}%`;

function shiftClass(shift) {
  if (Math.abs(shift) < 0.0005) return 'text-text-muted';
  return shift > 0 ? 'text-success' : 'text-error';
}

function Th({ children, right }) {
  return (
    <th className={`px-3 py-2 text-xs font-medium uppercase tracking-wide text-text-muted ${right ? 'text-right' : 'text-left'}`}>
      {children}
    </th>
  );
}

export default function BlackLittermanDetails({ data }) {
  const { views, skipped_views: skipped, weight_shifts: shifts, notes } = data;
  const skippedEntries = Object.entries(skipped);

  return (
    <div className="space-y-4">
      <div className="rounded-lg border border-border bg-surface p-4">
        <h3 className="mb-1 text-sm font-semibold text-text-main">Views used</h3>
        <p className="mb-3 text-xs text-text-muted">
          Sentiment is classified by FinBERT (ML); the blend itself is a closed-form Bayesian update (Math).
        </p>
        {views.length === 0 ? (
          <p className="text-sm text-text-muted">No views available — the result equals the equilibrium prior.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-border">
                  <Th>Asset</Th>
                  <Th>Source</Th>
                  <Th right>Sentiment</Th>
                  <Th right>Prior</Th>
                  <Th right>View</Th>
                  <Th right>Posterior</Th>
                  <Th right>Confidence</Th>
                </tr>
              </thead>
              <tbody>
                {views.map((v) => (
                  <tr key={v.ticker} className="border-b border-border/50">
                    <td className="px-3 py-2 text-text-main">{v.ticker}</td>
                    <td className="px-3 py-2 text-ml-text">{v.source}</td>
                    <td className="px-3 py-2 text-right text-text-muted">
                      {v.sentiment_score == null ? '—' : `${v.sentiment_score >= 0 ? '+' : ''}${v.sentiment_score.toFixed(2)} (${v.n_headlines})`}
                    </td>
                    <td className="px-3 py-2 text-right text-text-muted">{pct(v.prior_return)}</td>
                    <td className="px-3 py-2 text-right text-text-muted">{pct(v.view_return)}</td>
                    <td className="px-3 py-2 text-right text-text-main">{pct(v.posterior_return)}</td>
                    <td
                      className="px-3 py-2 text-right text-text-muted"
                      title="The view's own uncertainty (annual return). Smaller means the view is trusted more."
                    >
                      ±{pct(v.view_std)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        {skippedEntries.length > 0 && (
          <div className="mt-3 text-xs text-warning">
            <p className="mb-1 font-medium">No sentiment view for {skippedEntries.length} asset{skippedEntries.length === 1 ? '' : 's'} (their weight follows the equilibrium prior):</p>
            <ul className="list-disc space-y-0.5 pl-5">
              {skippedEntries.map(([t, why]) => (
                <li key={t}>
                  <span className="font-medium">{t}</span>: {why}
                </li>
              ))}
            </ul>
          </div>
        )}
      </div>

      <div className="rounded-lg border border-border bg-surface p-4">
        <h3 className="mb-1 text-sm font-semibold text-text-main">Effect of the views on the weights</h3>
        <p className="mb-3 text-xs text-text-muted">
          “No views” is the same optimizer with only the equilibrium prior, so the shift isolates what
          sentiment changed. “Historical” is the Phase 3 Markowitz on raw past returns.
        </p>
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-border">
                <Th>Asset</Th>
                <Th right>No views</Th>
                <Th right>With views</Th>
                <Th right>Shift</Th>
                <Th right>Historical</Th>
              </tr>
            </thead>
            <tbody>
              {shifts.map((s) => (
                <tr key={s.ticker} className="border-b border-border/50">
                  <td className="px-3 py-2 text-text-main">{s.ticker}</td>
                  <td className="px-3 py-2 text-right text-text-muted">{pct(s.prior_weight)}</td>
                  <td className="px-3 py-2 text-right text-text-main">{pct(s.bl_weight)}</td>
                  <td className={`px-3 py-2 text-right ${shiftClass(s.shift)}`}>{signedPct(s.shift)}</td>
                  <td className="px-3 py-2 text-right text-text-muted">{pct(s.historical_weight)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {notes.length > 0 && (
        <ul className="list-disc space-y-1 pl-5 text-xs text-text-muted">
          {notes.map((n) => (
            <li key={n}>{n}</li>
          ))}
        </ul>
      )}
    </div>
  );
}
