# SHAP Feature Importance (News-Enhanced Model)

SHAP values were calculated using XGBoost's native `pred_contribs=True` TreeSHAP implementation.

| Rank | Feature | Mean Absolute SHAP |
| ---: | :--- | ---: |
| 1 | `sentiment_lag_2` | 0.00095260 |
| 2 | `volume_change` | 0.00090938 |
| 3 | `rolling_vol_21d` | 0.00087779 |
| 4 | `daily_return` | 0.00084331 |
| 5 | `return_lag_1` | 0.00082006 |
| 6 | `sentiment_lag_3` | 0.00069325 |
| 7 | `return_lag_5` | 0.00063326 |
| 8 | `return_lag_2` | 0.00059072 |
| 9 | `mean_sentiment` | 0.00052011 |
| 10 | `article_count` | 0.00039060 |
| 11 | `rolling_vol_5d` | 0.00038803 |
| 12 | `sentiment_lag_1` | 0.00035154 |
| 13 | `article_count_lag_1` | 0.00032599 |
| 14 | `sentiment_rolling_3d` | 0.00029194 |

Visualization saved to `reports/figures/shap_summary.png`.
