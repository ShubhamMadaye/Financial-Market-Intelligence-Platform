# Time-Series & Statistical Analysis

- Total trading-day rows: **6768**
- Rows with aligned news: **2247**

## 1. Correlation: Sentiment vs. Next-Day Return & 5-Day Volatility (News Days)

| Feature | Target | Pearson r | Pearson p-value | Spearman rho | Spearman p-value |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `mean_sentiment` | `next_day_return` | 0.0271 | 0.1990 | 0.0195 | 0.3568 |
| `mean_sentiment` | `rolling_vol_5d` | -0.0264 | 0.2112 | -0.0018 | 0.9319 |
| `sentiment_lag_1` | `next_day_return` | -0.0167 | 0.4282 | -0.0143 | 0.4979 |
| `sentiment_lag_1` | `rolling_vol_5d` | -0.0280 | 0.1851 | 0.0082 | 0.6978 |
| `sentiment_rolling_3d` | `next_day_return` | 0.0006 | 0.9784 | -0.0010 | 0.9610 |
| `sentiment_rolling_3d` | `rolling_vol_5d` | -0.0477 | 0.0239 | -0.0042 | 0.8406 |
| `article_count` | `next_day_return` | 0.0006 | 0.9765 | -0.0076 | 0.7200 |
| `article_count` | `rolling_vol_5d` | 0.1395 | 0.0000 | 0.1263 | 0.0000 |

## 2. Positive vs. Negative Sentiment Days (Next-Day Return)
- Positive sentiment days (n=1176): mean next-day return = **0.00040**
- Negative sentiment days (n=318): mean next-day return = **0.00077**
- Welch's t-test: t = **-0.2214**, p = **0.8248**
