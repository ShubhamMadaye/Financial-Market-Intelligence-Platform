
import pandas as pd
from pathlib import Path

# Dataset paths
NEWS_PATH = Path("data/financial_news_sample.csv")
STOCK_PATH = Path("data/stock_prices.csv")


def inspect_dataset(path, name):

    print("\n" + "=" * 60)
    print(f"DATASET: {name}")
    print("=" * 60)

    if not path.exists():
        print(f"File not found: {path}")
        return

    df = pd.read_csv(path)

    print("\nShape:")
    print(df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate rows:")
    print(df.duplicated().sum())

    print("\nFirst 5 records:")
    print(df.head().to_string())

    print("\nStatistical summary:")
    print(df.describe(include="all").to_string())

    print("\nMemory usage:")
    print(f"{df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

    return df


news = inspect_dataset(NEWS_PATH, "FINANCIAL NEWS")

stocks = inspect_dataset(STOCK_PATH, "STOCK PRICES")
