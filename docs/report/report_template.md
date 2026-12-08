<!--
REPORT TEMPLATE (Phase 9.6d). Edit THIS file; never edit report.md (it is generated).

Build:  cd ai-service && python -m scripts.build_report
        (also run by `python -m scripts.reproduce`; CI fails if report.md is out of date)

Placeholders (filled from ai-service/reports/*.json; an unknown one stops the build):
  {{n:KEY:FORMAT}}           a headline number; KEY as in scripts/headlines.py, e.g.
                             backtest_main/platform/cagr
  {{j:FILE:PATH:FORMAT}}     any value in a report, dotted path, e.g.
                             ml_study.json:returns.power_vs_zero.xgboost.years_needed_for_observed_effect
  {{table:NAME}}             a generated table, e.g. {{table:T1_strategies}}
  {{figure:NAME:CAPTION}}    a generated figure, e.g. {{figure:F1_growth:Growth of 100}}
FORMAT: pct0 pct1 pct2 spct1 spct2 pts1 num2 snum2 num4 snum4 int comma raw

Lines starting with "> WRITE:" are guidance for you; delete each one once the prose is written.
Rule: every number in the prose comes from a placeholder. Never type a result by hand.
-->

# QuantAI: an explainable portfolio-optimisation platform for Indian investors

**Author:** _your name_ · **Supervisor:** _name_ · **Date:** _submission date_

## Abstract

> WRITE: 200-250 words. Problem (retail investors get allocations without reasons or honest
> evidence), approach (ML informs, maths decides, Gen AI explains; every claim tested out of
> sample), and the three results below, stated with their uncertainty.

- Volatility forecasting works: XGBoost's 20-day volatility error is {{n:ml_study/volatility/xgboost/mae:num4}} against
  persistence's {{j:ml_study.json:volatility.comparisons.xgboost.mean_loss_reference:num4}}
  (95% CI of the gain [{{n:ml_study/volatility/xgboost/ci_low:snum4}}, {{n:ml_study/volatility/xgboost/ci_high:snum4}}]).
- Return forecasting does not: against predicting zero, the best model's out-of-sample R² is
  {{n:ml_study/returns_vs_zero/xgboost/oos_r2:spct2}} (p {{n:ml_study/returns_vs_zero/xgboost/dm_p_value:num2}}).
- The allocation's measurable advantage over equal weight is a smaller maximum drawdown
  ({{n:backtest_main/platform/max_drawdown:pct1}} vs {{n:backtest_main/equal/max_drawdown:pct1}}), not a higher
  Sharpe ratio (difference {{n:backtest_main/comparisons/platform-vs-equal/sharpe_difference:snum2}}, 95% CI
  [{{n:backtest_main/comparisons/platform-vs-equal/sharpe_ci_low:snum2}}, {{n:backtest_main/comparisons/platform-vs-equal/sharpe_ci_high:snum2}}]).

## 1. Introduction

> WRITE: motivation (Indian retail investors, robo-advice, explainability), the research
> questions, and the contributions. Suggested research questions:
> RQ1. Can ML forecasts of return and volatility beat simple baselines out of sample on a
> 16-asset India + global universe? RQ2. Does a Black-Litterman allocation beat naive and
> risk-based portfolios after costs, and on which measure? RQ3. Can an LLM explain an
> allocation without stating numbers that were not computed?

## 2. Literature review

> WRITE: 1,500-2,500 words. One subsection per theme; for each, what the work showed and how
> this project uses or tests it.

### 2.1 Mean-variance optimisation and its estimation problem
> WRITE: Markowitz (1952); sensitivity of optimal weights to expected-return estimates.

### 2.2 Black-Litterman
> WRITE: Black and Litterman (1992); He and Litterman (1999). Equilibrium prior, views and
> their confidence; why a stated reference mix replaces market-cap weights here.

### 2.3 Tail risk: CVaR
> WRITE: Rockafellar and Uryasev (2000); CVaR as a coherent, optimisable tail measure.

### 2.4 Risk-based portfolios
> WRITE: minimum variance; equal risk contribution (Maillard, Roncalli and Teiletche 2010;
> Spinu 2013 for the algorithm used here).

### 2.5 Naive diversification as a benchmark
> WRITE: DeMiguel, Garlappi and Uppal (2009): 1/N is hard to beat out of sample.

### 2.6 Forecasting returns and volatility
> WRITE: return predictability is weak out of sample (Welch and Goyal 2008; Campbell and
> Thompson 2008 for out-of-sample R²); volatility clustering and EWMA (RiskMetrics 1996);
> gradient boosting (Chen and Guestrin 2016) and LSTM (Hochreiter and Schmidhuber 1997).

### 2.7 Evaluating forecasts and backtests honestly
> WRITE: walk-forward validation with an embargo (Lopez de Prado 2018); Diebold-Mariano with
> the Harvey-Leybourne-Newbold correction; multiple testing (Holm 1979); block bootstrap
> (Kunsch 1989) and Sharpe-ratio inference (Ledoit and Wolf 2008); backtest overfitting
> (Bailey et al. 2017).

### 2.8 Financial sentiment and LLM explanations
> WRITE: FinBERT (Araci 2019); hallucination risk in LLM-generated numbers and why grounding
> is enforced in code rather than trusted to the prompt.

## 3. Methodology

### 3.1 Data
> WRITE: universe, sources, currency handling, the bad-tick repair (peer-corroborated), the
> frozen snapshot and its hash.

- Universe: 16 assets (8 Indian large caps and the Sensex; US, international, emerging-market,
  bond and gold ETFs). Backtest window {{j:backtest_main.json:start_date:raw}} to
  {{j:backtest_main.json:end_date:raw}}, in rupees.
- Data hash of the backtest inputs: `{{j:backtest_main.json:run_manifest.data.sha256:raw}}`.

### 3.2 ML study design (pre-registered)
> WRITE: targets (20-day return, 20-day realised volatility), features, candidates, baselines,
> the expanding walk-forward with embargo, the decision rules fixed in docs/ML_Study_Protocol.md
> before results, and the post-hoc additions clearly labelled as such.

- {{n:ml_study/n_folds:int}} folds, {{n:ml_study/n_test_rows:comma}} test rows,
  {{j:ml_study.json:first_test_date:raw}} to {{j:ml_study.json:last_test_date:raw}}.

### 3.3 Allocation
> WRITE: Black-Litterman prior (reference mix, delta), views, Markowitz with a 25% cap,
> CVaR alternative, the risk dial (lambda presets).

### 3.4 Backtest design
> WRITE: point-in-time estimation, monthly rebalance, {{j:backtest_main.json:lookback_years:int}}-year window,
> {{j:backtest_main.json:cost_bps:raw}} bps cost, the eight strategies, paired moving-block bootstrap
> (21-day blocks, 2,000 resamples), the 19-variant sensitivity grid and crisis windows.

### 3.5 Explanation layer
> WRITE: facts computed by the maths layer, the LLM only words them, the number guard,
> retry then deterministic template.

## 4. System design

> WRITE: architecture (React, Express gateway, FastAPI service, MongoDB Atlas), the
> Math / ML / Gen AI layering, module boundaries, security (JWT, internal key), the daily
> sentiment job, CI, and reproducibility (one command, run manifests). A diagram is in the
> README (Mermaid); export it as an image for the report.

## 5. Results

### 5.1 Return forecasting (RQ1)
{{table:T6_ml_returns}}

{{figure:F6_ml_returns:Out-of-sample R² against predicting zero, with 95% intervals.}}

> WRITE: interpret. The pre-registered rule is technically passed against the historical mean,
> but zero beats the historical mean too, and nothing beats zero. Power: {{n:ml_study/power/xgboost/min_detectable_oos_r2:pct1}} is the smallest R²
> detectable with this much data.

### 5.2 Volatility forecasting (RQ1)
{{table:T7_ml_volatility}}

{{figure:F5_ml_volatility:Reduction in 20-day volatility error against each baseline, with 95% intervals.}}

> WRITE: interpret, including that part of the gain is mean reversion (AR(1) and EWMA rows),
> and which assets are not significant after Holm correction.

### 5.3 Allocation backtest (RQ2)
{{table:T1_strategies}}

{{figure:F1_growth:Growth of 100 in the walk-forward backtest (log scale).}}

{{table:T2_platform_vs_each}}

{{table:T3_each_vs_equal_weight}}

{{figure:F2_drawdown:Drawdown from the previous high.}}

> WRITE: interpret. Lower drawdown and tail loss than equal weight; Sharpe not distinguishable
> from equal weight or from the risk-based baselines.

### 5.4 Robustness
{{table:T4_robustness}}

{{figure:F3_robustness_sharpe:Sharpe difference against equal weight in each variant.}}

{{figure:F4_robustness_drawdown:Maximum-drawdown difference against equal weight in each variant.}}

{{table:T5_sub_periods}}

> WRITE: what survives every variant (drawdown) and what does not (Sharpe); the currency
> effect; calibrated delta as the one failure.

### 5.5 Explanation guard (RQ3)
{{table:T8_guard_evidence}}

> WRITE: what the guard guarantees (no unverified number reaches the user) and what it does
> not (meaning: signs, attribution, words, causal claims).

## 6. Limitations

> WRITE: expand each point (filled in chunk by chunk, as the plan requires).

- No untouched holdout: every date was seen during development; data after the frozen
  configuration date ({{j:backtest_study.json:frozen_on:raw}}) is the first genuine forward test.
- Sentiment cannot be backtested (about 30 days of headline history), so the backtested
  allocation is the production allocation without sentiment views.
- Rupee depreciation inflates the headline returns: in listing currency the platform's CAGR is
  {{n:backtest_study/currency_local/platform/cagr:pct1}} instead of {{n:backtest_study/production/platform/cagr:pct1}}.
- Survivorship bias in the Indian single stocks; the Sensex benchmark is a price index without dividends.
- The served forecasting models were trained on the original eight tickers; the 16-asset
  retrain (including the Colab LSTM) is outstanding.
- The explanation guard checks numbers, not meaning.
- Determinism is demonstrated on one machine and one lock file; other platforms may differ in
  the last digits.

## 7. Ethics, data and disclaimer

> WRITE: not investment advice and not a SEBI-registered adviser; data licensing (Yahoo
> Finance terms, why the price snapshot is not redistributed); news headlines and FinBERT
> biases; LLM use (no personal data sent; only computed facts); user data handling
> (passwords hashed, tokens); honest reporting of negative results.

## 8. Conclusion and future work

> WRITE: answer RQ1-RQ3 in one paragraph each. Future work: forward holdout after the frozen
> date, longer sentiment history, retraining on 16 assets, semantic checks for explanations
> (sign and attribution), transaction-cost and tax modelling.

## References

> Check every page range against the original before submission.

- Araci, D. (2019). FinBERT: Financial sentiment analysis with pre-trained language models. arXiv:1908.10063.
- Bailey, D. H., Borwein, J. M., Lopez de Prado, M. and Zhu, Q. J. (2017). The probability of backtest overfitting. *Journal of Computational Finance*, 20(4), 39-69.
- Black, F. and Litterman, R. (1992). Global portfolio optimization. *Financial Analysts Journal*, 48(5), 28-43.
- Campbell, J. Y. and Thompson, S. B. (2008). Predicting excess stock returns out of sample: Can anything beat the historical average? *Review of Financial Studies*, 21(4), 1509-1531.
- Chen, T. and Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD Conference*, 785-794.
- DeMiguel, V., Garlappi, L. and Uppal, R. (2009). Optimal versus naive diversification: How inefficient is the 1/N portfolio strategy? *Review of Financial Studies*, 22(5), 1915-1953.
- Diebold, F. X. and Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business and Economic Statistics*, 13(3), 253-263.
- Harvey, D., Leybourne, S. and Newbold, P. (1997). Testing the equality of prediction mean squared errors. *International Journal of Forecasting*, 13(2), 281-291.
- He, G. and Litterman, R. (1999). The intuition behind Black-Litterman model portfolios. Goldman Sachs Investment Management Research.
- Hochreiter, S. and Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8), 1735-1780.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65-70.
- J.P. Morgan/Reuters (1996). *RiskMetrics: Technical Document* (4th ed.).
- Kunsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *Annals of Statistics*, 17(3), 1217-1241.
- Ledoit, O. and Wolf, M. (2008). Robust performance hypothesis testing with the Sharpe ratio. *Journal of Empirical Finance*, 15(5), 850-859.
- Lopez de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.
- Maillard, S., Roncalli, T. and Teiletche, J. (2010). The properties of equally weighted risk contribution portfolios. *Journal of Portfolio Management*, 36(4), 60-70.
- Markowitz, H. (1952). Portfolio selection. *Journal of Finance*, 7(1), 77-91.
- Rockafellar, R. T. and Uryasev, S. (2000). Optimization of conditional value-at-risk. *Journal of Risk*, 2(3), 21-41.
- Spinu, F. (2013). An algorithm for computing risk parity weights. SSRN working paper.
- Welch, I. and Goyal, A. (2008). A comprehensive look at the empirical performance of equity premium prediction. *Review of Financial Studies*, 21(4), 1455-1508.
