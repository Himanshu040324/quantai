// frontend/src/modules/portfolio/internal/money.js
// NEW FILE
//
// Display/entry helpers for money. The API speaks integers in the smallest unit
// (paise); the UI speaks major units. Conversion happens ONLY here, and only
// at the edges: form input -> API request, and API response -> display.

export function toMinorUnits(majorText) {
  const value = Number(majorText);
  if (!Number.isFinite(value) || value < 0) return null;
  return Math.round(value * 100);
}

export function formatMoney(minorUnits) {
  return (minorUnits / 100).toLocaleString('en-IN', {
    style: 'currency',
    currency: 'INR',
    maximumFractionDigits: 0,
  });
}

export function formatProbability(p) {
  return `${(p * 100).toFixed(p > 0 && p < 0.01 ? 1 : 0)}%`;
}
