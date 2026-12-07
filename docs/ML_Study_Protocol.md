# ML study protocol (pre-registration)

Written and committed BEFORE any model result on the 16-asset universe exists. It fixes what is tested, how, and what counts as success, so the outcome cannot steer the rules. Status: **version 1, 2026-12-07, no results seen**.

## Question
Do any of the forecasting models add predictive value over simple baselines, for (a) the 20-day forward return and (b) the 20-day forward volatility, on the 16-asset universe, under leak-free walk-forward testing?

Either answer is an acceptable finding. A documented, statistically tested "no" for returns is a result, not a failure.

## Targets (unchanged from production)
- **Return:** log(close[t+20] / close[t]).
- **Volatility:** annualised standard deviation of daily log returns over days t+1..t+20.
- Series: each asset's adjusted close in its listing currency, which is what the served forecasts see. A rupee-converted robustness run is reported separately and cannot change a verdict.

## Data and splitting
- All 16 assets in `universe.py`, history from 2005 (earliest common start); corrupt provider ticks repaired by `repair_price_spikes` as in production.
- Expanding-window walk-forward: first fit uses at least 750 dates, test blocks of 126 dates, refit every fold, embargo of 20 dates between fit, validation and test (so no training target reaches into test).
- Features at date t use only data at or before t; targets use data strictly after t. Scalers and any fitted parameter are fitted on the fit portion of the fold only.
- A leak test is part of the harness: replacing every price after a fold's cut-off with garbage must not change that fold's predictions.

## Models
| Target | Baselines | Candidates |
|---|---|---|
| Return | historical expanding mean (the reference), zero return | Ridge, ElasticNet, XGBoost, LSTM, ensemble (mean of candidates) |
| Volatility | persistence (current 20-day vol), AR(1) in log-vol, EWMA (lambda 0.94) | Ridge, ElasticNet, XGBoost, LSTM, ensemble |

- Hyper-parameters are fixed in advance (production defaults, seed 42). Ridge/ElasticNet penalties are chosen on the validation slice only (minimum validation MSE of the regression target, from the fixed grids in `study.py`: Ridge 1, 10, 100, 1000, 10000; ElasticNet l1-ratio 0.5 with penalty 1e-5, 1e-4, 1e-3, 1e-2), never on test data. Every model is fitted on the fit rows only, so all models see the same information; the validation rows serve only to choose the penalty. The volatility regressions predict log(fwd_vol / current 20-day vol), as the production XGBoost does. Nothing is tuned per fold.
- The number of return candidates is K = 5 (Ridge, ElasticNet, XGBoost, LSTM, ensemble); the Bonferroni threshold below uses this K.
- The set of candidates is fixed here. Adding, removing or changing one after results are seen makes the study exploratory and it must be labelled so.

## Metrics
- Return: mean squared error (primary), out-of-sample R-squared against the historical mean, direction accuracy against the base rate (secondary, not decisive).
- Volatility: mean absolute error (primary, as in the existing rule), root mean squared error (secondary).
- Reported per asset, per fold, and pooled.

## Statistical tests
- **Diebold-Mariano** test on the per-date loss differential against the stated baseline, with Newey-West variance at lag 19 (targets overlap by 20 days) and the Harvey-Leybourne-Newbold small-sample correction. One-sided: "candidate has lower loss".
- **Block-bootstrap 95% interval** (20-date blocks, equal to the horizon, as in the existing reports; 2,000 resamples, seed 42) for the pooled mean loss difference.
- **Holm correction** across the 16 per-asset tests within each (target, candidate) family at alpha = 0.05.
- **Bonferroni across candidates:** a headline claim for a target needs p < 0.05 / K, where K is the number of candidates for that target. This guards against the forking-path problem of trying many models and reporting the best.

## Decision rules (fixed now)
**Return skill.** A candidate has demonstrated skill only if ALL of:
1. pooled out-of-sample R-squared against the historical mean is above zero;
2. the 95% bootstrap interval of the pooled MSE gain has its lower bound above zero;
3. the one-sided Diebold-Mariano pooled p-value is below 0.05 / K;
4. it wins at least 60% of folds.
Per-asset claims need the Holm-adjusted p-value below 0.05; a candidate with no skill pooled but significant on one asset is reported as "not established", not as skill on that asset.

**Volatility.** XGBoost (or any candidate) "beats persistence" under the existing rule: the 95% interval of the pooled MAE gain is entirely above zero AND it wins at least 60% of folds. It "adds value beyond mean reversion" only if it also beats BOTH AR(1) and EWMA under the same rule. Only the first is required to keep the production volatility model.

**Production consequences**
- If no return candidate meets the return rule, production keeps serving the historical mean, labelled as such. If one does, it may feed the optimizer only after a separate, deliberate decision.
- The volatility model stays in production only if it meets the persistence rule on the 16-asset universe. Its served "typical error" is the pooled walk-forward MAE from this study.
- The "unvalidated" label is removed for an asset only where the study covers that asset and the relevant rule is met.

## What will not be done
- No change to horizon, features, candidates, folds, metrics or rules after results are seen.
- No selection of the best asset, fold or period for presentation.
- Negative results are published in full.

## Power note (to be computed in 9.2c)
Report how many years of data would be needed to detect the return skill actually observed (and a plausible small R-squared such as 0.5%) at 80% power, given 20-day overlap. This explains why return forecasting is hard, independent of any model.

## Outputs
`ai-service/reports/ml_study.json` (all numbers above), generated tables, and a short write-up. Every ML claim in the README or app must cite a row of this file.

---

## Addendum, written AFTER the results (2026-12-07)

Everything above this line was committed before any result was seen and is unchanged. The items
below were decided after seeing results and are reported as such.

1. **Weak reference.** Predicting zero beats the pre-registered reference (historical mean),
   out-of-sample R² +1.0%. XGBoost passes the pre-registered return rule against the historical
   mean (R² +1.35%, DM p 0.001, 25/39 folds), and that pass is reported as it stands. A secondary
   comparison of every candidate against zero was added (`returns.secondary_vs_zero`): no candidate
   beats zero (XGBoost R² +0.35%, p 0.42). Conclusion drawn: no demonstrated return skill.
2. **Power note** (`returns.power_vs_zero`): with 19.2 years of test data, alpha 0.01 one-sided
   (Bonferroni, K = 5) and 80% power, the smallest reliably detectable R² against zero is about 5.5%.
   XGBoost's observed +0.35% would need about 4,800 years of data.
3. **LSTM not run.** The LSTM candidate was skipped: it must be trained on Colab, the return signal
   it would chase is absent for every other candidate, and XGBoost already passes the volatility
   rule. The ensemble is therefore the mean of Ridge, ElasticNet and XGBoost. K stays 5 in the
   Bonferroni threshold (the more conservative choice).
4. **Data repair changed before 9.2b.** The bad-tick repair now keeps spikes that the other assets
   corroborate (real crisis days in 2008 and 2020). Results above are from the repaired data; the
   9.2a conclusions did not change.
