
from huggingface_hub import HfApi, hf_hub_download
from pathlib import Path
import pandas as pd

REPO = "beachside1234/FNSPID"

TICKERS = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL",
    "TSLA", "JPM", "WMT", "XOM", "PFE"
]

api = HfApi()

files = api.list_repo_files(
    repo_id=REPO,
    repo_type="dataset"
)

stock_files = {
    Path(f).stem.upper(): f
    for f in files
    if f.startswith("Stock_price/full_history/")
    and f.endswith(".parquet")
}

Path("data").mkdir(exist_ok=True)

frames = []

for ticker in TICKERS:
    if ticker not in stock_files:
        print("Not available:", ticker)
        continue

    print("Downloading:", ticker)

    path = hf_hub_download(
        repo_id=REPO,
        repo_type="dataset",
        filename=stock_files[ticker]
    )

    df = pd.read_parquet(path)

    df["ticker"] = ticker
    df["date"] = pd.to_datetime(df["date"])

    df = df[
        (df["date"] >= "2021-01-01") &
        (df["date"] < "2024-01-01")
    ]

    frames.append(df)

if frames:
    result = pd.concat(frames, ignore_index=True)
    result.to_csv("data/stock_prices.csv", index=False)

    print("\nSaved:", result.shape)
    print(result.groupby("ticker").size())
else:
    print("No matching ticker files found.")
