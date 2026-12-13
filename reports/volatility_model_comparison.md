# Volatility Prediction Model Comparison (`future_vol_5d`)

- **Train:** 2021-02-03 to 2023-02-09 (4581 rows)
- **Validation:** 2023-02-10 to 2023-07-19 (981 rows)
- **Test:** 2023-07-20 to 2023-12-20 (972 rows)

| Model & Split | RMSE | MAE | R² |
| :--- | ---: | ---: | ---: |
| Baseline (Val) | 0.169074 | 0.108472 | 0.2435 |
| News-Enhanced (Val) | 0.173300 | 0.112274 | 0.2052 |
| Baseline (Test) | 0.128572 | 0.098047 | 0.2470 |
| News-Enhanced (Test) | 0.131811 | 0.100556 | 0.2086 |
