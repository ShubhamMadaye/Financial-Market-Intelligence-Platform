from pathlib import Path
import pandas as pd

RAW_NEWS_PATH = Path("data/financial_news_sample.csv")
CLEAN_NEWS_PATH = Path("data/processed/cleaned_news.csv")


def clean_news(input_path: Path = RAW_NEWS_PATH, output_path: Path = CLEAN_NEWS_PATH) -> pd.DataFrame:
    """Clean and standardise the financial news dataset."""
    df = pd.read_csv(input_path)
    initial_rows = len(df)

    # Drop 100%-empty metadata columns if present
    df = df.drop(columns=[c for c in ["Publisher", "Author"] if c in df.columns])

    # Standardise column names
    df = df.rename(
        columns={
            "Date": "date",
            "Article_title": "headline",
            "Stock_symbol": "ticker",
            "Url": "url",
        }
    )

    # Standardise ticker symbols and text fields
    df["ticker"] = df["ticker"].astype(str).str.strip().str.upper()
    df["headline"] = df["headline"].astype(str).str.strip()
    df["url"] = df["url"].astype(str).str.strip()

    # Drop missing or empty headlines/tickers
    df = df[df["headline"].ne("") & df["headline"].ne("nan")]
    df = df[df["ticker"].ne("") & df["ticker"].ne("nan")]

    # Standardise dates to YYYY-MM-DD
    df["date"] = pd.to_datetime(df["date"], errors="coerce", utc=True).dt.strftime("%Y-%m-%d")
    df = df.dropna(subset=["date"])

    # Remove duplicate articles (same date, ticker, headline; then duplicate URLs)
    df = df.drop_duplicates(subset=["date", "ticker", "headline"], keep="first")
    df = df.drop_duplicates(subset=["url"], keep="first")

    df = df.sort_values(["date", "ticker"]).reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"Cleaned news: {initial_rows} -> {len(df)} rows saved to {output_path}")
    return df


if __name__ == "__main__":
    clean_news()
