from pathlib import Path
import pandas as pd

RAW_STOCK_PATH = Path("data/stock_prices.csv")
CLEAN_STOCK_PATH = Path("data/processed/cleaned_stock_prices.csv")


def clean_stock(input_path: Path = RAW_STOCK_PATH, output_path: Path = CLEAN_STOCK_PATH) -> pd.DataFrame:
    """Clean and standardise the stock prices dataset."""
    df = pd.read_csv(input_path)
    initial_rows = len(df)

    # Standardise column names (e.g., 'adj close' -> 'adj_close')
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    # Standardise ticker symbols
    df["ticker"] = df["ticker"].astype(str).str.strip().str.upper()

    # Standardise dates to YYYY-MM-DD
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    df = df.dropna(subset=["date", "ticker"])

    # Handle missing or invalid prices/volumes
    price_cols = ["open", "high", "low", "close", "adj_close"]
    df = df.dropna(subset=price_cols + ["volume"])
    for col in price_cols:
        df = df[df[col] > 0]
    df = df[df["volume"] >= 0]

    # Deduplicate on (date, ticker)
    df = df.drop_duplicates(subset=["date", "ticker"], keep="first")
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"Cleaned stock prices: {initial_rows} -> {len(df)} rows saved to {output_path}")
    return df


if __name__ == "__main__":
    clean_stock()
