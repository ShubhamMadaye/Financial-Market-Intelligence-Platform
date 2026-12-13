# Volatility Prediction Robustness Summary

## 1. Leakage & Split Verification
- `future_vol_5d` is computed strictly from `t+1` to `t+5` daily returns per ticker.
- A **5-day embargo** was applied before validation and test boundaries so no training/validation target overlaps the next split.
- Identical test observations used for all comparisons: **n = 972** (2023-07-20 to 2023-12-20).
- Overall paired squared-error t-test (Baseline - Enhanced): t = **-2.7478**, p = **0.0061**.

## 2. Direction of Volatility Change (`future_vol_5d > rolling_vol_5d`)
- Baseline directional accuracy: **69.86%**
- News-Enhanced directional accuracy: **67.49%**

## 3. Key Findings
- **Per-ticker:** See `reports/robustness/ticker_performance.csv` and `reports/robustness/figures/ticker_comparison.png`. Note that `JPM` and `PFE` have 0 news articles in the raw news sample.
- **Time periods:** See `reports/robustness/period_performance.csv` and `reports/robustness/figures/period_comparison.png`.
- **Feature ablation:** See `reports/robustness/feature_ablation.csv` and `reports/robustness/figures/feature_ablation.png`.
