// frontend/src/modules/portfolio/internal/backtestStyle.js
// NEW FILE (Phase 9.3c)
//
// One colour and dash per backtest strategy, shared by the growth and drawdown charts so a
// strategy looks the same everywhere (colour follows the strategy, never its rank).

// Platform = the Math category colour; the others use neutral tokens so the recommended
// strategy is the one that stands out.
export const STRATEGY_COLORS = {
  platform: 'var(--color-math)',
  historical: 'var(--color-secondary)',
  min_cvar: 'var(--color-primary)',
  min_variance: 'var(--color-success)',
  risk_parity: 'color-mix(in oklab, var(--color-secondary) 50%, var(--color-warning))',
  sixty_forty: 'color-mix(in oklab, var(--color-primary) 45%, var(--color-text-muted))',
  equal: 'var(--color-warning)',
  benchmark: 'var(--color-text-muted)',
};

// Simple rule-based baselines are dashed so the optimizers stand apart.
export const DASHED = new Set(['min_variance', 'risk_parity', 'sixty_forty', 'equal', 'benchmark']);

// One row per date with a column per strategy id; `valueOf` maps each strategy's curve.
export function mergeCurves(strategies, valueOf = (s) => s.curve) {
  const rows = new Map();
  for (const s of strategies) {
    for (const p of valueOf(s)) {
      const row = rows.get(p.date) ?? { date: p.date };
      row[s.id] = p.value;
      rows.set(p.date, row);
    }
  }
  return [...rows.values()].sort((a, b) => a.date.localeCompare(b.date));
}

// Each curve point carries `drawdown`: the DAILY drawdown from the running peak, sampled at
// month ends by the API. Using it (not month-end values) keeps intra-month highs in the peak.
export function drawdownCurve(curve) {
  return curve.map((p) => ({ date: p.date, value: p.drawdown }));
}

const MONTH_MS = (365.25 / 12) * 24 * 3600 * 1000;
const monthsBetween = (a, b) => Math.round((new Date(b) - new Date(a)) / MONTH_MS);
const AT_HIGH = -1e-9;

// The deepest month-end drawdown, the last month-end at a high before it, and the first
// month-end back at a high after it (null if not yet recovered). Dates are month-granular; the
// depth shown should be the strategy's true daily max drawdown (metrics.max_drawdown).
export function worstDrawdownEpisode(curve) {
  if (!curve.length) return null;
  let troughIdx = 0;
  curve.forEach((p, i) => {
    if (p.drawdown < curve[troughIdx].drawdown) troughIdx = i;
  });
  if (curve[troughIdx].drawdown >= AT_HIGH) return null;
  let peakIdx = troughIdx;
  while (peakIdx > 0 && curve[peakIdx].drawdown < AT_HIGH) peakIdx -= 1;
  const recovered = curve.slice(troughIdx).find((p) => p.drawdown >= AT_HIGH);
  const peak = curve[peakIdx];
  const trough = curve[troughIdx];
  return {
    peakDate: peak.date,
    troughDate: trough.date,
    recoveryDate: recovered?.date ?? null,
    monthsDown: monthsBetween(peak.date, trough.date),
    monthsToRecover: recovered ? monthsBetween(trough.date, recovered.date) : null,
  };
}
