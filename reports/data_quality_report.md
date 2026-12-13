# Data Quality Report

## 1. Overview
| Dataset | File | Rows | Columns | Memory |
| :--- | :--- | :---: | :---: | :---: |
| Financial News | `data/financial_news_sample.csv` | 5,000 | 6 | 1.09 MB |
| Stock Prices | `data/stock_prices.csv` | 6,768 | 8 | 0.50 MB |

---

## 2. Financial News (`data/financial_news_sample.csv`)

### Schema & Missing Values
| Column | Data Type | Missing Count | Missing % | Notes |
| :--- | :--- | :---: | :---: | :--- |
| `Date` | `str` | 0 | 0% | UTC timestamp strings (e.g. `2021-01-04 00:00:00+00:00`) |
| `Article_title` | `str` | 0 | 0% | 0 empty/whitespace-only titles |
| `Stock_symbol` | `str` | 0 | 0% | 7 unique tickers |
| `Url` | `str` | 0 | 0% | 4,872 unique URLs |
| `Publisher` | `float64` | 5,000 | 100% | Completely empty |
| `Author` | `float64` | 5,000 | 100% | Completely empty |

### Date Range & Timing
- **Range:** `2021-01-04 00:00:00+00:00` to `2023-12-16 22:00:00+00:00` (851 unique timestamps, 0 invalid dates)
- **Weekend articles:** 383 articles fall on Saturday/Sunday (will need alignment to the next trading day during integration).

### Duplicates
- **Exact duplicate rows:** 0
- **Duplicate `(Date, Stock_symbol, Article_title)`:** 0
- **Duplicate `Article_title`:** 357 (4,643 unique titles)
- **Duplicate `Url`:** 128 (4,872 unique URLs)

### Ticker Distribution
| Ticker | Article Count |
| :--- | :---: |
| `NVDA` | 897 |
| `TSLA` | 880 |
| `AAPL` | 873 |
| `MSFT` | 863 |
| `WMT` | 514 |
| `XOM` | 512 |
| `AMZN` | 461 |

---

## 3. Stock Prices (`data/stock_prices.csv`)

### Schema & Missing Values
| Column | Data Type | Missing Count | Missing % | Notes |
| :--- | :--- | :---: | :---: | :--- |
| `date` | `str` | 0 | 0% | `YYYY-MM-DD` format |
| `open` | `float64` | 0 | 0% | Min: 26.13, Max: 502.16 |
| `high` | `float64` | 0 | 0% | Min: 26.73, Max: 505.48 |
| `low` | `float64` | 0 | 0% | Min: 25.76, Max: 494.12 |
| `close` | `float64` | 0 | 0% | Min: 26.13, Max: 504.09 |
| `adj close` | `float64` | 0 | 0% | Min: 26.13, Max: 504.05 |
| `volume` | `int64` | 0 | 0% | Min: 2,882,500, Max: 306,590,600 |
| `ticker` | `str` | 0 | 0% | 9 unique tickers |

### Date Range & Integrity Checks
- **Range:** `2021-01-04` to `2023-12-28` (752 unique trading days, 0 invalid dates)
- **Duplicate `(date, ticker)`:** 0
- **Anomalies (`high < low`, non-positive prices, non-positive volume):** 0

### Ticker Distribution
All 9 tickers have complete coverage of **752 trading days** each:
`AAPL`, `AMZN`, `JPM`, `MSFT`, `NVDA`, `PFE`, `TSLA`, `WMT`, `XOM`.

---

## 4. Cross-Dataset Alignment & Issues to Address in Step 2
1. **Ticker Mismatch:** All 7 news tickers (`AAPL`, `AMZN`, `MSFT`, `NVDA`, `TSLA`, `WMT`, `XOM`) are present in `stock_prices.csv`. Two stock tickers (`JPM`, `PFE`) have **no news articles** in `financial_news_sample.csv`.
2. **Column Naming:** News uses PascalCase (`Date`, `Article_title`, `Stock_symbol`, `Url`), while stocks use lowercase (`date`, `ticker`, `adj close` with a space). Standardise to `snake_case` (`date`, `ticker`, `headline`, `url`, `adj_close`, etc.).
3. **Empty Columns:** Drop `Publisher` and `Author` from the news dataset (100% null).
4. **Date Standardisation & Weekend News:** Convert `Date` in news to `YYYY-MM-DD` (matching `stock_prices.csv`) and decide how to map the 383 weekend/non-trading-day articles (e.g., roll forward to the next trading day during Step 3 integration).
5. **Deduplication:** Inspect and deduplicate repeated `Article_title` / `Url` entries per `(date, ticker)` if needed.
