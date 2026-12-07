// frontend/src/lib/ui/chartTheme.js
// NEW FILE (Phase 8)
//
// One chart look. Everything references design tokens (CSS variables), so charts follow the
// light/dark theme automatically and no hex value lives in component code.
// Series colours are distinct in hue AND lightness so they stay separable for colour-blind users.

export const CHART = {
  grid: 'var(--color-border)',
  axis: 'var(--color-text-muted)',
  line: 'var(--color-secondary)',
  good: 'var(--color-success)',
  bad: 'var(--color-error)',
  math: 'var(--color-math)',
  ml: 'var(--color-ml)',
  genai: 'var(--color-genai)',
};

// Allocation slices, in a fixed order so a ticker keeps its colour. The first eight are the
// theme colours; the next eight are softer mixes of the same hues so sixteen assets stay
// distinguishable in both themes.
const BASE_SLICES = [
  'var(--color-math)',
  'var(--color-secondary)',
  'var(--color-success)',
  'var(--color-text-muted)',
  'var(--color-ml)',
  'var(--color-genai)',
  'var(--color-warning)',
  'var(--color-border)',
];
export const SLICE_COLORS = [
  ...BASE_SLICES,
  ...BASE_SLICES.map((c) => `color-mix(in srgb, ${c} 55%, var(--color-surface-raised))`),
];

export const AXIS_PROPS = { stroke: CHART.axis, fontSize: 12, tickLine: false };

export const TOOLTIP_STYLE = {
  backgroundColor: 'var(--color-surface-raised)',
  border: '1px solid var(--color-border)',
  borderRadius: '12px',
  boxShadow: '0 10px 30px -12px rgb(0 0 0 / 0.5)',
  color: 'var(--color-text-main)',
};
