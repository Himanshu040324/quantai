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

// Drawdown from the running peak at every point (0 at a new high, negative below it).
export function drawdownCurve(curve) {
  let peak = -Infinity;
  return curve.map((p) => {
    peak = Math.max(peak, p.value);
    return { date: p.date, value: p.value / peak - 1 };
  });
}

const MONTH_MS = (365.25 / 12) * 24 * 3600 * 1000;
const monthsBetween = (a, b) => Math.round((new Date(b) - new Date(a)) / MONTH_MS);

// The worst peak-to-trough fall and how long it took to get back to the old peak.
export function worstDrawdownEpisode(curve) {
  if (!curve.length) return null;
  let peakIdx = 0;
  let worst = { depth: 0, peakIdx: 0, troughIdx: 0 };
  curve.forEach((p, i) => {
    if (p.value >= curve[peakIdx].value) peakIdx = i;
    const depth = p.value / curve[peakIdx].value - 1;
    if (depth < worst.depth) worst = { depth, peakIdx, troughIdx: i };
  });
  if (worst.depth === 0) return null;
  const peak = curve[worst.peakIdx];
  const trough = curve[worst.troughIdx];
  const recoveredAt = curve.slice(worst.troughIdx).find((p) => p.value >= peak.value);
  return {
    depth: worst.depth,
    peakDate: peak.date,
    troughDate: trough.date,
    recoveryDate: recoveredAt?.date ?? null,
    monthsDown: monthsBetween(peak.date, trough.date),
    monthsToRecover: recoveredAt ? monthsBetween(trough.date, recoveredAt.date) : null,
  };
}
