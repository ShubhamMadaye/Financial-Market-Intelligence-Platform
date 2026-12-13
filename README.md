# Financial-Market-Intelligence-Platform
Financial Market Intelligence Platform combining financial news, stock market data, NLP, time-series analysis, and explainable ML to investigate how news sentiment relates to stock returns and market volatility. Built with Python and real-world financial datasets.

# Financial Market Intelligence Platform

An end-to-end financial data analytics project exploring the relationship between financial news, market sentiment, stock returns, and market volatility using real-world financial datasets.

## Overview

Financial markets respond to multiple factors, including company performance, economic conditions, investor expectations, and breaking news.

This project aims to investigate whether information contained in financial news can provide useful signals about stock market behaviour.

The platform combines data engineering, natural language processing (NLP), statistical analysis, time-series modelling, and explainable machine learning to study the relationship between news sentiment and stock price movements.

The objective is to move beyond conventional historical price analysis by incorporating financial news as an additional source of information.

## Project Objectives

- Collect and process real-world financial news and historical stock market data.
- Build a structured dataset connecting financial news with publicly traded companies.
- Perform exploratory data analysis on stock prices, returns, and volatility.
- Apply NLP techniques to analyse the sentiment of financial news.
- Investigate relationships between news sentiment and subsequent stock movements.
- Develop machine learning models to study market volatility.
- Use explainable AI techniques to understand the contribution of different predictive features.

## Dataset

The project uses the **FNSPID (Financial News and Stock Price Integration Dataset)**.

Dataset sources:

- [Original FNSPID GitHub Repository](https://github.com/Zdong104/FNSPID_Financial_News_Dataset)
- [FNSPID on Hugging Face](https://huggingface.co/datasets/Zihan1004/FNSPID)
- [Hugging Face dataset mirror](https://huggingface.co/datasets/beachside1234/FNSPID)

FNSPID provides historical financial news and stock market information.

### Selected Companies

The intended company universe includes:

| Company | Ticker |
|---|---|
| Apple | AAPL |
| Microsoft | MSFT |
| NVIDIA | NVDA |
| Amazon | AMZN |
| Alphabet | GOOGL |
| Tesla | TSLA |
| JPMorgan Chase | JPM |
| Walmart | WMT |
| Exxon Mobil | XOM |
| Pfizer | PFE |

**Data availability note:** GOOGL was not available in the stock-price files retrieved during the initial extraction. The current stock-price dataset contains nine companies.

### Analysis Period

January 2021 – December 2023

### Current Data Collection Status

- Stock prices: 6,768 records successfully extracted.
- Companies: 9.
- Trading-day observations: 752 per company.
- News data: Extraction and inspection in progress.
- News extraction target: A manageable subset of approximately 5,000 original records.

The project prioritises extracting a representative subset of original records rather than downloading the entire multi-gigabyte dataset.

## Technology Stack

| Area | Technologies |
|---|---|
| Programming | Python |
| Data manipulation | Pandas |
| Data processing | PyArrow |
| Data acquisition | Requests, Hugging Face Hub |
| Data storage | CSV, Parquet |
| Exploratory analysis | Pandas, Matplotlib |
| NLP | To be implemented |
| Machine Learning | To be implemented |
| Explainable AI | SHAP (planned) |

## Project Architecture

The intended pipeline consists of the following stages:

1. **Data Acquisition**
   - Retrieve financial news and stock-price records.
   - Select relevant companies and the required date range.
   - Avoid unnecessary full-dataset downloads.

2. **Data Extraction**
   - Extract relevant records from Parquet datasets.
   - Filter data by ticker and date.
   - Preserve original records and source information.

3. **Data Cleaning and Processing**
   - Handle missing and duplicate records.
   - Standardise timestamps and company identifiers.
   - Prepare structured datasets for analysis.

4. **Exploratory Data Analysis**
   - Examine stock price movements.
   - Calculate daily returns.
   - Analyse historical volatility.
   - Explore news distribution across companies and time.

5. **Financial News NLP**
   - Process and clean financial news text.
   - Perform sentiment classification.
   - Aggregate sentiment at the company and daily levels.

6. **Market Analysis and Modelling**
   - Examine relationships between news sentiment and stock returns.
   - Investigate whether news sentiment contains information about subsequent volatility.
   - Compare price-only models with models incorporating news-derived features.

7. **Explainable Machine Learning**
   - Analyse model predictions.
   - Apply SHAP to understand feature contributions.
   - Evaluate whether sentiment-related features improve model interpretation and predictive performance.

## Planned Analysis

### 1. Stock Market Analysis

Calculate and investigate:

- Daily percentage returns.
- Rolling volatility.
- Price trends.
- Trading volume.
- Company-level market behaviour.

### 2. Financial News Sentiment

Extract sentiment information from financial news and aggregate it by:

- Company.
- Publication date.
- Daily sentiment score.
- Positive, negative, and neutral sentiment distribution.

### 3. News and Market Relationships

Investigate questions such as:

- Do negative news events correspond with increased market volatility?
- Does positive news sentiment coincide with changes in stock returns?
- Does news sentiment provide additional information beyond historical price data?
- Are some companies more sensitive to news sentiment than others?

### 4. Predictive Modelling

Compare two modelling approaches:

**Baseline model**
- Historical returns.
- Rolling volatility.
- Trading volume.
- Price-derived indicators.

**News-enhanced model**
- Historical market features.
- News sentiment scores.
- News frequency.
- Aggregated sentiment indicators.

The purpose is to evaluate whether incorporating news-derived features improves model performance.

### 5. Explainability

Use SHAP to investigate:

- Which features contribute most to predictions?
- How much do sentiment features influence model outputs?
- Does the importance of sentiment vary between companies?
- Are predictions driven primarily by historical market behaviour or news-related information?

## Repository Structure

```text
financial-market-intelligence/
│
├── data/
│   ├── raw/
│   │   ├── stock_prices.csv
│   │   └── news/
│   │
│   └── processed/
│
├── scripts/
│   ├── get_stock_files.py
│   ├── inspectnews.py
│   ├── inspectnews_remote.py
│   └── test_range.py
│
├── notebooks/
│   ├── exploratory_data_analysis.ipynb
│   ├── news_sentiment_analysis.ipynb
│   └── market_volatility_analysis.ipynb
│
├── models/
│
├── reports/
│
├── main.py
├── requirements.txt
└── README.md
```

*The directory structure represents the intended organisation; some directories and analysis scripts are planned rather than implemented.*

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/financial-market-intelligence.git

cd financial-market-intelligence
```

Create a virtual environment:

```bash
uv venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
uv pip install -r requirements.txt
```

Run the project:

```bash
python main.py
```

## Current Progress

- [x] Identify and inspect FNSPID dataset sources.
- [x] Identify ticker-specific stock-price Parquet files.
- [x] Select the initial company universe and analysis period.
- [x] Extract historical stock prices for nine companies.
- [x] Save extracted stock data as CSV.
- [ ] Inspect the financial news dataset schema.
- [ ] Extract the selected financial news records.
- [ ] Clean and integrate news and stock-price data.
- [ ] Perform exploratory data analysis.
- [ ] Implement financial news sentiment analysis.
- [ ] Investigate news sentiment and market volatility.
- [ ] Develop and evaluate predictive models.
- [ ] Apply SHAP for model explainability.

## Research Direction

The central research question is:

**Can financial news sentiment provide additional information for understanding and analysing stock market volatility beyond historical price and volume data?**

The project aims to investigate this question through empirical analysis rather than assuming that news sentiment directly causes market movements.

## Disclaimer

This project is intended for educational, research, and portfolio purposes only. It does not provide financial advice, investment recommendations, or guaranteed market predictions.

## Acknowledgements

The project uses the FNSPID Financial News and Stock Price Integration Dataset. Credit goes to the original dataset authors and contributors.

- [FNSPID Repository](https://github.com/Zdong104/FNSPID_Financial_News_Dataset)
- [FNSPID Dataset](https://huggingface.co/datasets/Zihan1004/FNSPID)
