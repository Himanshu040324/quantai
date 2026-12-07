// frontend/src/modules/portfolio/AssetOptions.jsx
//
// The <option> list for every asset picker, grouped by asset class. One component so the
// three pickers (price chart, explanation, ...) cannot drift apart.

import { GROUPED_UNIVERSE } from './internal/tickerUniverse';

export default function AssetOptions() {
  return GROUPED_UNIVERSE.map((group) => (
    <optgroup key={group.id} label={group.label}>
      {group.assets.map((t) => (
        <option key={t.ticker} value={t.ticker}>
          {t.label} ({t.ticker})
        </option>
      ))}
    </optgroup>
  ));
}
