// frontend/src/modules/portfolio/MethodologyPage.jsx
// NEW FILE (Phase 9.6c)
//
// Methodology and Evidence: what was tested, what held up and what did not, each claim with its
// numbers and the report it comes from. Every sentence is built server-side from the saved
// reports (GET /evidence), so this page, the README and the generated tables cannot disagree.

import { Link } from 'react-router-dom';
import ThemeToggle from '../../lib/theme/ThemeToggle';
import { Card, ErrorBanner, Logo, Section, Skeleton } from '../../lib/ui';
import { useEvidence } from './internal/useEvidence';

const CLAIM_CATEGORY = { volatility: 'ml', returns: 'ml', drawdown: 'math', sharpe: 'math', baselines: 'math' };

const OUTCOME_STYLE = {
  caught: 'text-success',
  'correctly allowed': 'text-success',
  'false alarm (strict by design)': 'text-warning',
  'missed (known gap)': 'text-error',
};

function Claim({ c }) {
  return (
    <Card accent={CLAIM_CATEGORY[c.id]}>
      <div className="mb-2 flex flex-wrap items-start justify-between gap-2">
        <h3 className="text-base font-semibold text-text-main">{c.title}</h3>
        <span
          className={`rounded-full px-2.5 py-0.5 text-xs font-semibold ring-1 ring-inset ${
            c.supported ? 'text-success ring-success/40' : 'text-error ring-error/40'
          }`}
        >
          {c.supported ? 'supported by the data' : 'NOT supported by the data'}
        </span>
      </div>
      <p className="text-sm leading-relaxed text-text-main">{c.statement}</p>
      <p className="mt-2 text-xs text-text-muted">Source: {c.source}</p>
    </Card>
  );
}

function GuardTable({ guard }) {
  return (
    <div className="space-y-3">
      <div className="overflow-x-auto rounded-lg border border-border">
        <table className="w-full min-w-[48rem] text-sm">
          <thead>
            <tr className="border-b border-border text-left text-text-muted">
              <th className="px-3 py-2 font-medium">Reply given to the guard</th>
              <th className="px-3 py-2 font-medium">Category</th>
              <th className="px-3 py-2 font-medium">Reply wrong?</th>
              <th className="px-3 py-2 font-medium">Flagged?</th>
              <th className="px-3 py-2 font-medium">Outcome</th>
            </tr>
          </thead>
          <tbody>
            {guard.cases.map((c) => (
              <tr key={c.id} className="border-b border-border align-top last:border-0">
                <td className="px-3 py-2 text-text-main">
                  &ldquo;{c.reply}&rdquo;
                  <span className="block text-xs text-text-muted">{c.note}</span>
                </td>
                <td className="px-3 py-2 text-text-muted">{c.category}</td>
                <td className="px-3 py-2 text-text-main">{c.reply_is_wrong ? 'yes' : 'no'}</td>
                <td className="px-3 py-2 text-text-main">
                  {c.guard_flagged ? `yes (${c.unmatched_numbers.join(', ')})` : 'no'}
                </td>
                <td className={`px-3 py-2 font-medium ${OUTCOME_STYLE[c.outcome] ?? 'text-text-main'}`}>{c.outcome}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="text-xs text-text-muted">
        Facts given to the model: {guard.facts.map((f) => `[${f.id}] ${f.text}`).join(' ')}
      </p>
      <ul className="list-disc space-y-1 pl-5 text-sm text-text-main">
        <li>{guard.what_happens_on_a_flag}</li>
        <li>{guard.not_caught}</li>
      </ul>
    </div>
  );
}

function Reproducibility({ rep }) {
  const short = (h) => (h ? `${h.slice(0, 12)}...` : '-');
  return (
    <div className="space-y-4">
      <p className="text-sm text-text-main">
        One command regenerates every number, table and figure from a frozen, hashed price snapshot:{' '}
        <code className="rounded bg-surface-raised px-1.5 py-0.5 text-xs">{rep.command}</code>
      </p>
      <div className="overflow-x-auto rounded-lg border border-border">
        <table className="w-full min-w-[36rem] text-sm">
          <thead>
            <tr className="border-b border-border text-left text-text-muted">
              <th className="px-3 py-2 font-medium">Report</th>
              <th className="px-3 py-2 font-medium">Generated</th>
              <th className="px-3 py-2 font-medium">Code commit</th>
              <th className="px-3 py-2 font-medium">Data hash</th>
            </tr>
          </thead>
          <tbody>
            {Object.entries(rep.reports).map(([k, m]) => (
              <tr key={k} className="border-b border-border last:border-0">
                <td className="px-3 py-2 text-text-main">{k}</td>
                <td className="px-3 py-2 text-text-muted">{m.generated_at ? m.generated_at.slice(0, 10) : '-'}</td>
                <td className="px-3 py-2 font-mono text-xs text-text-muted">{short(m.commit)}</td>
                <td className="px-3 py-2 font-mono text-xs text-text-muted">{short(m.data_sha256)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="grid gap-4 sm:grid-cols-2">
        {[
          ['Generated tables', rep.tables],
          ['Generated figures', rep.figures],
        ].map(([label, items]) => (
          <div key={label}>
            <h3 className="mb-1 text-sm font-semibold text-text-main">{label}</h3>
            <ul className="space-y-0.5 text-sm">
              {items.map((t) => (
                <li key={t.id}>
                  <a href={t.url} target="_blank" rel="noreferrer" className="text-primary underline-offset-2 hover:underline">
                    {t.id}
                  </a>
                </li>
              ))}
            </ul>
          </div>
        ))}
      </div>
    </div>
  );
}

export default function MethodologyPage() {
  const { state, data: ev, error, reload } = useEvidence();

  return (
    <div className="min-h-screen bg-background">
      <header className="sticky top-0 z-30 border-b border-border bg-background/75 backdrop-blur-xl">
        <div className="mx-auto flex max-w-6xl items-center justify-between gap-3 px-4 py-3 sm:px-6">
          <Logo />
          <div className="flex items-center gap-2">
            <Link to="/dashboard" className="rounded-full px-3.5 py-1.5 text-sm text-text-muted hover:bg-surface-raised hover:text-text-main">
              Back to dashboard
            </Link>
            <ThemeToggle />
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-4 pb-20 sm:px-6">
        <h1 className="pt-10 text-3xl font-semibold text-text-main">Methodology and evidence</h1>
        <p className="mt-2 max-w-3xl text-sm leading-relaxed text-text-muted">
          What was tested, what held up and what did not. Every statement below is assembled from the saved study
          reports, and the claims that failed are shown as plainly as the ones that passed.
        </p>

        {(state === 'loading' || state === 'idle') && <Skeleton className="mt-8 h-64 w-full" label="Loading the evidence" />}
        {state === 'error' && <ErrorBanner className="mt-8" message={error} onRetry={reload} />}

        {ev && (
          <>
            <Section
              id="claims"
              title="Findings"
              description={`ML study: ${ev.ml_study.n_folds} expanding walk-forward folds, ${ev.ml_study.n_test_rows.toLocaleString('en-IN')} test rows, ${ev.ml_study.first_test_date} to ${ev.ml_study.last_test_date}, rules fixed in advance (${ev.ml_study.protocol}). Backtest: ${ev.backtest.start_date} to ${ev.backtest.end_date}, ${ev.backtest.n_rebalances} monthly rebalances, ${ev.backtest.lookback_years}-year window, ${ev.backtest.cost_bps} bps cost, ${ev.backtest.n_variants} sensitivity variants. All intervals are 95% paired block-bootstrap intervals.`}
            >
              <div className="grid gap-4 lg:grid-cols-2">
                {ev.claims.map((c) => (
                  <Claim key={c.id} c={c} />
                ))}
              </div>
            </Section>

            <Section
              id="guard"
              title="Can the explanations invent numbers?"
              category="genai"
              description="The language model only words numbers computed by the maths layer. A guard checks that every number in its reply appears in those facts. These fixed adversarial replies were run through the real guard: what it catches, what it correctly allows, where it is stricter than needed, and what it cannot catch."
            >
              <GuardTable guard={ev.guard} />
            </Section>

            <Section id="reproducibility" title="Reproducibility">
              <Reproducibility rep={ev.reproducibility} />
            </Section>

            <Section id="limitations" title="Limitations">
              <ul className="list-disc space-y-1.5 pl-5 text-sm text-text-main">
                {ev.limitations.map((l) => (
                  <li key={l}>{l}</li>
                ))}
              </ul>
            </Section>
          </>
        )}
      </main>
    </div>
  );
}
