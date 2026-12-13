# Financial Market Intelligence Platform

An end-to-end data science and machine learning pipeline investigating whether **financial news sentiment** provides additional predictive information for **stock returns** and **future realised volatility** beyond historical price and volume data.

---

## Project Structure

```text
├── data/
│   ├── financial_news_sample.csv          # Raw financial news (5,000 rows)
│   ├── stock_prices.csv                   # Raw daily stock prices (6,768 rows)
│   └── processed/
│       ├── cleaned_news.csv
│       ├── cleaned_stock_prices.csv
│       ├── integrated_market_data.parquet
│       ├── news_sentiment.csv
│       ├── daily_sentiment.csv
│       └── market_features.parquet
├── Financial News Data Acquisition & Preprocessing Pipeline/
│   └── data_audit.py                      # Step 1: Initial data profiling
├── src/
│   ├── preprocessing/
│   │   ├── clean_news.py                  # Step 2: News cleaning
│   │   └── clean_stock.py                 # Step 2: Stock price cleaning
│   ├── integration/
│   │   └── merge_datasets.py              # Step 3: Trading-day alignment
│   ├── analysis/
│   │   └── exploratory_analysis.py        # Step 4: EDA & visualizations
│   ├── nlp/
│   │   └── sentiment_analysis.py          # Step 5: VADER sentiment scoring
│   ├── features/
│   │   └── feature_engineering.py         # Step 6: Lagged features & stats tests
│   └── modeling/
│       ├── train.py                       # Step 7a: Return prediction
│       ├── explain.py                     # Step 7a: Return SHAP explainability
│       ├── train_volatility.py            # Step 7b: Volatility prediction & SHAP
│       └── robustness_checks.py           # Step 8: Per-ticker, period & ablation checks
├── models/                                # Saved XGBoost models
└── reports/                               # Markdown reports & figures
```

---

## Key Empirical Findings

1. **Data Quality & Alignment:**
   - Stock prices cover **9 tickers** (`AAPL`, `AMZN`, `JPM`, `MSFT`, `NVDA`, `PFE`, `TSLA`, `WMT`, `XOM`) across **752 trading days** (`2021-01-04` to `2023-12-28`).
   - Financial news covers **7 of the 9 tickers** (`4,872` deduplicated articles; `JPM` and `PFE` have 0 articles). Weekend/holiday articles were forward-aligned to the next trading day.
2. **Return Prediction (`next_day_return`):**
   - Both Baseline (Test R² = `-0.0479`, Dir. Acc = `48.18%`) and News-Enhanced (Test R² = `-0.0463`, Dir. Acc = `50.30%`) perform near/below a mean-prediction benchmark. Adding news sentiment yields only marginal improvement.
3. **Volatility Prediction (`future_vol_5d`):**
   - Both models achieve positive out-of-sample explanatory power, but the **Market-Only Baseline** (Test R² = `0.2470`, RMSE = `0.128572`) outperforms the **News-Enhanced** model (Test R² = `0.2086`, RMSE = `0.131811`).
4. **Robustness & Ablation:**
   - With a 5-day embargo around chronological splits (`n = 972` test observations), the baseline has statistically significantly lower squared error overall (`t = -2.7478`, `p = 0.0061`) and higher volatility-direction accuracy (`69.86%` vs. `67.49%`).
   - Feature ablation shows `market_plus_sentiment_scores` (`R² = 0.2525`) slightly edges out `market_only` (`R² = 0.2495`) when `article_count` features are excluded, indicating that raw article-count spikes add noise out-of-sample.

---

## How to Run

```powershell
.\.venv\Scripts\python.exe "Financial News Data Acquisition & Preprocessing Pipeline/data_audit.py"
.\.venv\Scripts\python.exe src/preprocessing/clean_news.py
.\.venv\Scripts\python.exe src/preprocessing/clean_stock.py
.\.venv\Scripts\python.exe src/integration/merge_datasets.py
.\.venv\Scripts\python.exe src/analysis/exploratory_analysis.py
.\.venv\Scripts\python.exe src/nlp/sentiment_analysis.py
.\.venv\Scripts\python.exe src/features/feature_engineering.py
.\.venv\Scripts\python.exe src/modeling/train_volatility.py
.\.venv\Scripts\python.exe src/modeling/robustness_checks.py
```
