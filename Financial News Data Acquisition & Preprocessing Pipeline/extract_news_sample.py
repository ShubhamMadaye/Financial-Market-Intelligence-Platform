
import fsspec
import pyarrow.parquet as pq
import pandas as pd
import os

URL = (
    "https://huggingface.co/datasets/beachside1234/FNSPID/"
    "resolve/main/Stock_news/nasdaq_exteral_data.parquet"
)

TICKERS = [
    "AAPL", "AMZN", "JPM", "MSFT", "NVDA",
    "PFE", "TSLA", "WMT", "XOM"
]

START_DATE = pd.Timestamp("2021-01-01")
END_DATE = pd.Timestamp("2024-01-01")

SAMPLE_SIZE = 5000

columns = [
    "Date", "Article_title", "Stock_symbol",
    "Url", "Publisher", "Author"
]

print("Connecting to remote dataset...")

frames = []

with fsspec.open(URL, "rb", block_size=1024 * 1024) as f:
    pf = pq.ParquetFile(f)

    candidate_groups = []

    # Find row groups overlapping 2021–2023
    for i in range(pf.metadata.num_row_groups):
        rg = pf.metadata.row_group(i)

        for j in range(rg.num_columns):
            col = rg.column(j)

            if col.path_in_schema == "Date" and col.statistics:
                min_date = pd.Timestamp(col.statistics.min).tz_localize(None)
                max_date = pd.Timestamp(col.statistics.max).tz_localize(None)

                if max_date >= START_DATE and min_date < END_DATE:
                    candidate_groups.append(i)

                break

    print("Candidate row groups:", len(candidate_groups))

    if not candidate_groups:
        raise ValueError("No row groups found for the requested date range.")

    # Read candidate groups
    for count, group_id in enumerate(candidate_groups, start=1):
        table = pf.read_row_group(group_id, columns=columns)
        frames.append(table.to_pandas())

        if count % 10 == 0:
            print(f"Processed {count}/{len(candidate_groups)} groups")

if not frames:
    raise ValueError("No records extracted.")

print("Combining records...")

df = pd.concat(frames, ignore_index=True)

# Clean dates and tickers
df["Date"] = pd.to_datetime(df["Date"], utc=True, errors="coerce")
df["Stock_symbol"] = (
    df["Stock_symbol"].astype(str).str.strip().str.upper()
)

df = df.dropna(subset=["Date", "Article_title"])

# Filter target period and companies
df = df[
    (df["Date"] >= pd.Timestamp("2021-01-01", tz="UTC"))
    & (df["Date"] < pd.Timestamp("2024-01-01", tz="UTC"))
    & (df["Stock_symbol"].isin(TICKERS))
].copy()

# Remove duplicates
df = df.drop_duplicates(
    subset=["Date", "Stock_symbol", "Article_title"]
)

if df.empty:
    raise ValueError("No matching news records found.")

# Reproducible sample
df = df.sample(
    n=min(SAMPLE_SIZE, len(df)),
    random_state=42
)

df = df.sort_values("Date").reset_index(drop=True)

# Save
os.makedirs("data", exist_ok=True)

output_path = "data/financial_news_sample.csv"
df.to_csv(output_path, index=False)

print("\n--- EXTRACTION COMPLETE ---")
print("Records:", len(df))
print("Date range:", df["Date"].min(), "to", df["Date"].max())

print("\nRecords per ticker:")
print(df["Stock_symbol"].value_counts().reindex(TICKERS, fill_value=0))

print("\nSaved to:", output_path)
