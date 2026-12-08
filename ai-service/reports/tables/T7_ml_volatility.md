### Table 7. 20-day volatility forecasts: mean absolute error vs baselines

| Model | Baseline | Model MAE | Baseline MAE | Error reduction | Gain 95% CI | Folds won |
|---|---|---|---|---|---|---|
| ar1_logvol | persistence | 0.0606 | 0.0661 | +8.3% | [+0.0037, +0.0076] | 38/39 |
| ewma | persistence | 0.0612 | 0.0661 | +7.5% | [+0.0038, +0.0063] | 37/39 |
| ridge | persistence | 0.0577 | 0.0661 | +12.7% | [+0.0059, +0.0117] | 39/39 |
| elastic_net | persistence | 0.0583 | 0.0661 | +11.9% | [+0.0052, +0.0112] | 38/39 |
| xgboost | persistence | 0.0565 | 0.0661 | +14.6% | [+0.0072, +0.0128] | 39/39 |
| ensemble | persistence | 0.0567 | 0.0661 | +14.3% | [+0.0068, +0.0129] | 39/39 |
| ridge | ar1_logvol | 0.0577 | 0.0606 | +4.8% | [+0.0019, +0.0043] | 35/39 |
| ridge | ewma | 0.0577 | 0.0612 | +5.6% | [+0.0012, +0.0061] | 27/39 |
| elastic_net | ar1_logvol | 0.0583 | 0.0606 | +3.9% | [+0.0009, +0.0041] | 34/39 |
| elastic_net | ewma | 0.0583 | 0.0612 | +4.7% | [+0.0004, +0.0058] | 27/39 |
| xgboost | ar1_logvol | 0.0565 | 0.0606 | +6.9% | [+0.0032, +0.0054] | 38/39 |
| xgboost | ewma | 0.0565 | 0.0612 | +7.6% | [+0.0025, +0.0073] | 33/39 |
| ensemble | ar1_logvol | 0.0567 | 0.0606 | +6.5% | [+0.0028, +0.0055] | 38/39 |
| ensemble | ewma | 0.0567 | 0.0612 | +7.3% | [+0.0021, +0.0073] | 32/39 |
