// frontend/src/modules/portfolio/internal/format.js
// NEW FILE (Phase 8) - display-only number formatting shared by the ML panels.
// Money here is a market figure from a data vendor (not the user's integer-paise capital).

import { assetMeta } from './tickerUniverse';

export const pct = (v, digits = 1) => (v == null ? '-' : `${(v * 100).toFixed(digits)}%`);
export const signedPct = (v, digits = 1) =>
  v == null ? '-' : `${v >= 0 ? '+' : ''}${(v * 100).toFixed(digits)}%`;
export const signed = (v, digits = 2) => (v == null ? '-' : `${v >= 0 ? '+' : ''}${v.toFixed(digits)}`);

// Listing currency comes from the universe registry (the Sensex is an index: points, not money).
export function currencyFor(ticker) {
  return assetMeta(ticker)?.currency ?? (ticker.endsWith('.NS') ? 'INR' : 'USD');
}

export function compactMoney(value, ticker) {
  if (value == null) return '-';
  if (assetMeta(ticker)?.kind === 'index') {
    return new Intl.NumberFormat(undefined, { notation: 'compact', maximumFractionDigits: 2 }).format(value);
  }
  return new Intl.NumberFormat(undefined, {
    style: 'currency',
    currency: currencyFor(ticker),
    notation: 'compact',
    maximumFractionDigits: 2,
  }).format(value);
}

export function timeAgo(iso) {
  const days = (Date.now() - new Date(iso).getTime()) / 86400000;
  if (days < 1) return 'today';
  if (days < 2) return 'yesterday';
  return `${Math.floor(days)} days ago`;
}
