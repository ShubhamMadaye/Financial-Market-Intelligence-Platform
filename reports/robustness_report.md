# Volatility Model Robustness Report (Test Set)

## 1. Performance by Ticker

| Ticker | N | Base RMSE | Enh RMSE | Base R² | Enh R² | Better Model |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| AAPL | 108 | 0.0860 | 0.0911 | -0.4459 | -0.6234 | Baseline |
| AMZN | 108 | 0.1563 | 0.1543 | -0.1778 | -0.1481 | News-Enhanced |
| JPM | 108 | 0.0748 | 0.0736 | -0.9028 | -0.8447 | News-Enhanced |
| MSFT | 108 | 0.0925 | 0.0968 | -0.2994 | -0.4211 | Baseline |
| NVDA | 108 | 0.1480 | 0.1594 | -0.0807 | -0.2528 | Baseline |
| PFE | 108 | 0.1225 | 0.1227 | -0.0473 | -0.0516 | Baseline |
| TSLA | 108 | 0.2035 | 0.2102 | -0.4135 | -0.5081 | Baseline |
| WMT | 108 | 0.1225 | 0.1242 | -0.2187 | -0.2518 | Baseline |
| XOM | 108 | 0.0972 | 0.0969 | -0.2282 | -0.2200 | News-Enhanced |

## 2. Performance by Month

| Month | N | Base RMSE | Enh RMSE | Base R² | Enh R² | Better Model |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| 2023-07 | 72 | 0.1127 | 0.1146 | 0.3640 | 0.3432 | Baseline |
| 2023-08 | 207 | 0.1405 | 0.1457 | 0.3321 | 0.2822 | Baseline |
| 2023-09 | 180 | 0.1109 | 0.1200 | 0.2906 | 0.1697 | Baseline |
| 2023-10 | 198 | 0.1444 | 0.1434 | 0.1711 | 0.1820 | News-Enhanced |
| 2023-11 | 189 | 0.1321 | 0.1356 | 0.0847 | 0.0353 | Baseline |
| 2023-12 | 126 | 0.1063 | 0.1057 | 0.2074 | 0.2166 | News-Enhanced |
