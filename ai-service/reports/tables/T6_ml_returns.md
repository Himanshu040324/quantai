### Table 6. 20-day return forecasts, 16 assets, expanding walk-forward

| Model | OOS R² vs historical mean | DM p | Folds won | Assets significant (Holm) | Passes pre-registered rule | OOS R² vs zero (added after results) | DM p vs zero |
|---|---|---|---|---|---|---|---|
| zero | +1.01% | 0.299 | 17/39 | 0/16 | baseline | - | - |
| ridge | -0.22% | 0.629 | 23/39 | 0/16 | False | -1.24% | 0.715 |
| elastic_net | +0.81% | 0.018 | 25/39 | 0/16 | False | -0.20% | 0.550 |
| xgboost | +1.35% | 0.001 | 25/39 | 0/16 | True | +0.35% | 0.421 |
| ensemble | +0.78% | 0.037 | 25/39 | 0/16 | False | -0.23% | 0.555 |

39 folds, 74,283 test rows, 2008-03-05 to 2026-11-05. Rules: docs/ML_Study_Protocol.md.
