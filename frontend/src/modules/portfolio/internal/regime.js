// frontend/src/modules/portfolio/internal/regime.js
// NEW FILE (Phase 8.6a) - volatility "regime" label from numbers the forecast already carries.
//
// The XGBoost volatility forecast is compared with the last observed volatility (the persistence
// baseline). The move only counts as a regime change when it exceeds the model's own measured
// typical error; inside that band the honest reading is "steady". No new model, no new request.

export const REGIMES = {
  rising: { label: 'Volatility rising', tone: 'warn', hint: 'The model expects larger price swings than recently observed.' },
  easing: { label: 'Volatility easing', tone: 'ml', hint: 'The model expects calmer markets than recently observed.' },
  steady: { label: 'Volatility steady', tone: 'muted', hint: 'Expected change is within the model\'s typical error.' },
};

/** @returns {'rising'|'easing'|'steady'|null} null when the volatility came from the baseline itself. */
export function volatilityRegime(forecast) {
  if (!forecast || forecast.volatility_source !== 'xgboost') return null;
  const { xgb_vol: predicted, persistence_vol: observed } = forecast.components ?? {};
  const tolerance = forecast.volatility_typical_error;
  if (predicted == null || observed == null || tolerance == null) return null;
  const change = predicted - observed;
  if (change > tolerance) return 'rising';
  if (change < -tolerance) return 'easing';
  return 'steady';
}

/** Next `n` weekdays after an ISO date (exchange holidays are not modelled; the axis is indicative). */
export function nextWeekdays(isoDate, n) {
  const out = [];
  const d = new Date(`${isoDate}T00:00:00Z`);
  while (out.length < n) {
    d.setUTCDate(d.getUTCDate() + 1);
    const day = d.getUTCDay();
    if (day !== 0 && day !== 6) out.push(d.toISOString().slice(0, 10));
  }
  return out;
}

/**
 * Chart rows for the 20-day outlook: a cone that widens from the last close to the 95% interval.
 * Log returns, so price = last * exp(r). Width grows with sqrt(time) like the underlying diffusion.
 */
export function outlookRows(lastDate, lastClose, forecast) {
  const [lo, hi] = forecast.return_interval_95;
  const h = forecast.horizon_days;
  const mid = forecast.expected_return_20d;
  return nextWeekdays(lastDate, h).map((date, i) => {
    const t = (i + 1) / h;
    const k = Math.sqrt(t);
    return {
      date,
      mid: lastClose * Math.exp(mid * t),
      band: [lastClose * Math.exp(mid * t + (lo - mid) * k), lastClose * Math.exp(mid * t + (hi - mid) * k)],
    };
  });
}
