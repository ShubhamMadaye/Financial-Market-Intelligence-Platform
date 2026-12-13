from pathlib import Path
import pandas as pd

CLEAN_NEWS_PATH = Path("data/processed/cleaned_news.csv")
CLEAN_STOCK_PATH = Path("data/processed/cleaned_stock_prices.csv")
INTEGRATED_PATH = Path("data/processed/integrated_market_data.parquet")


def merge_datasets(
    news_path: Path = CLEAN_NEWS_PATH,
    stock_path: Path = CLEAN_STOCK_PATH,
    output_path: Path = INTEGRATED_PATH,
) -> pd.DataFrame:
    """Integrate cleaned news and stock prices into a single parquet dataset."""
    news = pd.read_csv(news_path)
    stocks = pd.read_csv(stock_path)

    # Parse dates for sorting and forward-alignment
    news["date_dt"] = pd.to_datetime(news["date"])
    stocks["date_dt"] = pd.to_datetime(stocks["date"])

    # Compute daily return per ticker
    stocks = stocks.sort_values(["ticker", "date_dt"]).reset_index(drop=True)
    stocks["daily_return"] = stocks.groupby("ticker")["close"].pct_change()

    # Align each news article to its ticker's same or next trading day
    news_sorted = news.sort_values("date_dt").reset_index(drop=True)
    trading_days = stocks[["ticker", "date_dt", "date"]].sort_values("date_dt").reset_index(drop=True)

    aligned_news = pd.merge_asof(
        news_sorted[["ticker", "date_dt", "headline"]],
        trading_days,
        on="date_dt",
        by="ticker",
        direction="forward",
    )

    # Drop any news that falls after the last available trading date for a ticker
    aligned_news = aligned_news.dropna(subset=["date"])

    # Left-join aligned news onto stock trading days
    integrated = stocks.merge(
        aligned_news[["ticker", "date", "headline"]],
        on=["ticker", "date"],
        how="left",
    )

    integrated = integrated[["ticker", "date", "headline", "close", "daily_return", "volume"]]
    integrated = integrated.sort_values(["ticker", "date"]).reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    integrated.to_parquet(output_path, index=False)

    matched_news = integrated["headline"].notna().sum()
    print(f"Integrated dataset: {len(integrated)} rows ({matched_news} with news) saved to {output_path}")
    return integrated


if __name__ == "__main__":
    merge_datasets()
