# SHAP Feature Importance (Volatility News-Enhanced Model)

SHAP values were calculated using XGBoost's native `pred_contribs=True` TreeSHAP implementation.

| Rank | Feature | Mean Absolute SHAP |
| ---: | :--- | ---: |
| 1 | `rolling_vol_21d` | 0.078345 |
| 2 | `return_lag_1` | 0.009786 |
| 3 | `return_lag_2` | 0.009692 |
| 4 | `rolling_vol_5d` | 0.008881 |
| 5 | `volume_change` | 0.007365 |
| 6 | `return_lag_5` | 0.006751 |
| 7 | `article_count` | 0.006076 |
| 8 | `daily_return` | 0.005898 |
| 9 | `sentiment_lag_1` | 0.004185 |
| 10 | `sentiment_rolling_3d` | 0.004117 |
| 11 | `article_count_lag_1` | 0.002007 |
| 12 | `sentiment_lag_2` | 0.001232 |
| 13 | `sentiment_lag_3` | 0.001123 |
| 14 | `mean_sentiment` | 0.001093 |

Visualization saved to `reports/figures/volatility_shap_summary.png`.
