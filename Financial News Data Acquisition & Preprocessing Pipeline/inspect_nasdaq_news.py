
import fsspec
import pyarrow.parquet as pq

url = (
    "https://huggingface.co/datasets/"
    "beachside1234/FNSPID/resolve/main/"
    "Stock_news/nasdaq_exteral_data.parquet"
)

print("Connecting to NASDAQ news dataset...")

try:
    with fsspec.open(url, "rb", block_size=1024 * 1024) as file:
        pf = pq.ParquetFile(file)
        metadata = pf.metadata

        print("\n--- DATASET INFORMATION ---")
        print("Total rows:", metadata.num_rows)
        print("Row groups:", metadata.num_row_groups)
        print("Columns:", pf.schema.names)

        print("\n--- ROW GROUP DATE RANGES ---")

        for i in range(metadata.num_row_groups):
            group = metadata.row_group(i)

            date_stats = None
            ticker_stats = None

            for j in range(group.num_columns):
                col = group.column(j)

                if col.path_in_schema == "Date":
                    date_stats = col.statistics

                elif col.path_in_schema == "Stock_symbol":
                    ticker_stats = col.statistics

            if date_stats:
                date_min = str(date_stats.min)[:19]
                date_max = str(date_stats.max)[:19]
            else:
                date_min = date_max = "Unavailable"

            if ticker_stats:
                ticker_min = ticker_stats.min
                ticker_max = ticker_stats.max
            else:
                ticker_min = ticker_max = "Unavailable"

            print(
                f"Group {i:03d} | "
                f"Rows: {group.num_rows:>9} | "
                f"Date: {date_min} -> {date_max} | "
                f"Ticker: {ticker_min} -> {ticker_max}"
            )

except Exception as e:
    print("\nERROR:", repr(e))


date_mins = []
date_maxs = []

for i in range(pf.metadata.num_row_groups):
    rg = pf.metadata.row_group(i)

    for j in range(rg.num_columns):
        col = rg.column(j)

        if col.path_in_schema == "Date" and col.statistics:
            date_mins.append(str(col.statistics.min))
            date_maxs.append(str(col.statistics.max))

print("\n--- OVERALL DATE RANGE ---")
print("Earliest date:", min(date_mins))
print("Latest date:", max(date_maxs))
