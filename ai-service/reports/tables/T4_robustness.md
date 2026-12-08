### Table 4. Sensitivity and ablation: platform minus equal weight, one setting changed per row

| Group | Setting | Platform CAGR / Sharpe / MDD | Equal weight CAGR / Sharpe / MDD | Sharpe diff [95% CI] | Max drawdown diff, pts [95% CI] | Daily CVaR 95% diff, pts [95% CI] |
|---|---|---|---|---|---|---|
| production | Production settings | 12.6% / 1.30 / -16.2% | 14.2% / 1.06 / -34.9% | +0.25 [-0.00, +0.51] no clear difference | +18.7 [+4.8, +23.4] better | +0.62 [+0.46, +0.79] better |
| transaction cost | 0 bps | 12.7% / 1.31 / -16.2% | 14.3% / 1.06 / -34.8% | +0.25 [-0.00, +0.51] no clear difference | +18.7 [+4.8, +23.4] better | +0.62 [+0.46, +0.79] better |
| transaction cost | 25 bps | 12.5% / 1.29 / -16.2% | 14.1% / 1.05 / -35.0% | +0.24 [-0.01, +0.50] no clear difference | +18.8 [+4.8, +23.4] better | +0.62 [+0.46, +0.79] better |
| transaction cost | 50 bps | 12.3% / 1.27 / -16.2% | 14.0% / 1.04 / -35.1% | +0.23 [-0.02, +0.49] no clear difference | +18.9 [+4.8, +23.5] better | +0.62 [+0.46, +0.79] better |
| rebalance frequency | quarterly | 12.5% / 1.29 / -15.7% | 13.8% / 1.04 / -34.8% | +0.25 [+0.00, +0.52] better | +19.1 [+4.7, +24.0] better | +0.60 [+0.45, +0.76] better |
| rebalance frequency | annual | 13.0% / 1.33 / -15.7% | 14.2% / 1.08 / -32.0% | +0.25 [-0.00, +0.51] no clear difference | +16.3 [+4.4, +22.3] better | +0.54 [+0.41, +0.69] better |
| estimation window | 1 years | 12.4% / 1.29 / -16.7% | 15.0% / 1.08 / -35.5% | +0.21 [-0.05, +0.45] no clear difference | +18.8 [+5.3, +23.6] better | +0.69 [+0.54, +0.85] better |
| estimation window | 2 years | 12.0% / 1.25 / -16.3% | 14.2% / 1.04 / -35.5% | +0.21 [-0.03, +0.46] no clear difference | +19.3 [+5.0, +23.1] better | +0.66 [+0.52, +0.82] better |
| estimation window | 5 years | 12.8% / 1.38 / -15.6% | 14.8% / 1.26 / -24.6% | +0.12 [-0.17, +0.40] no clear difference | +8.9 [+1.3, +15.4] better | +0.37 [+0.27, +0.48] better |
| risk aversion | lambda 1.2 | 13.7% / 1.15 / -25.8% | 14.2% / 1.06 / -34.9% | +0.09 [-0.07, +0.26] no clear difference | +9.1 [+2.0, +15.4] better | +0.26 [+0.16, +0.37] better |
| risk aversion | lambda 4.0 | 12.5% / 1.33 / -15.6% | 14.2% / 1.06 / -34.9% | +0.27 [-0.03, +0.58] no clear difference | +19.3 [+4.8, +25.7] better | +0.67 [+0.49, +0.86] better |
| risk aversion | lambda 8.0 | 12.4% / 1.33 / -15.1% | 14.2% / 1.06 / -34.9% | +0.27 [-0.07, +0.63] no clear difference | +19.8 [+4.5, +27.3] better | +0.68 [+0.50, +0.89] better |
| currency | listing currency (no INR conversion, ~hedged) | 8.6% / 1.07 / -22.0% | 11.8% / 0.89 / -40.6% | +0.18 [-0.04, +0.42] no clear difference | +18.6 [+5.3, +23.7] better | +0.80 [+0.63, +0.99] better |
| reference-mix prior | equal weights (1/N) | 12.9% / 1.28 / -18.8% | 14.2% / 1.06 / -34.9% | +0.22 [+0.07, +0.38] better | +16.1 [+4.1, +18.2] better | +0.54 [+0.42, +0.67] better |
| reference-mix prior | stated mix perturbed +/-30% (seed 7) | 12.8% / 1.29 / -16.9% | 14.2% / 1.06 / -34.9% | +0.23 [+0.00, +0.47] better | +18.0 [+4.7, +22.2] better | +0.58 [+0.44, +0.72] better |
| BL delta | delta calibrated in each window | 11.8% / 1.02 / -27.2% | 14.2% / 1.06 / -34.9% | -0.04 [-0.30, +0.26] no clear difference | +7.7 [-1.0, +16.8] no clear difference | +0.27 [+0.13, +0.44] better |
| BL delta | delta 5.0 | 13.5% / 1.16 / -24.8% | 14.2% / 1.06 / -34.9% | +0.10 [-0.06, +0.28] no clear difference | +10.1 [+2.6, +16.5] better | +0.31 [+0.20, +0.41] better |
| risk-free rate | +6.5% on every expected return | 12.6% / 1.30 / -16.2% | 14.2% / 1.06 / -34.9% | +0.25 [-0.00, +0.51] no clear difference | +18.7 [+4.8, +23.4] better | +0.62 [+0.46, +0.79] better |
| ablation | EWMA volatilities in the covariance (proxy for a volatility forecast) | 12.6% / 1.31 / -17.0% | 14.2% / 1.06 / -34.9% | +0.25 [+0.03, +0.50] better | +17.9 [+5.0, +22.1] better | +0.62 [+0.47, +0.78] better |

Positive drawdown and CVaR differences mean the platform lost less.
