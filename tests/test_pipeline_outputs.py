from pathlib import Path
import pandas as pd


def test_processed_datasets_exist_and_nonempty():
    expected = [
        Path("data/processed/cleaned_news.csv"),
        Path("data/processed/cleaned_stock_prices.csv"),
        Path("data/processed/integrated_market_data.parquet"),
        Path("data/processed/news_sentiment.csv"),
        Path("data/processed/daily_sentiment.csv"),
        Path("data/processed/market_features.parquet"),
    ]
    for path in expected:
        assert path.exists(), f"Missing processed dataset: {path}"
        assert path.stat().st_size > 0, f"Empty processed dataset: {path}"


def test_market_features_schema():
    df = pd.read_parquet("data/processed/market_features.parquet")
    required_cols = {
        "ticker", "date", "close", "volume", "daily_return", "next_day_return",
        "rolling_vol_5d", "rolling_vol_21d", "mean_sentiment", "sentiment_lag_1", "article_count",
    }
    assert required_cols.issubset(df.columns)
    assert len(df) == 6768


def test_reports_and_models_exist():
    expected = [
        Path("models/baseline_model.json"),
        Path("models/news_enhanced_model.json"),
        Path("models/vol_baseline_model.json"),
        Path("models/vol_news_enhanced_model.json"),
        Path("reports/model_comparison.md"),
        Path("reports/volatility_model_comparison.md"),
        Path("reports/robustness/robustness_summary.md"),
        Path("reports/robustness/ticker_performance.csv"),
        Path("reports/robustness/feature_ablation.csv"),
    ]
    for path in expected:
        assert path.exists(), f"Missing artifact: {path}"


if __name__ == "__main__":
    test_processed_datasets_exist_and_nonempty()
    test_market_features_schema()
    test_reports_and_models_exist()
    print("All pipeline output tests passed.")
