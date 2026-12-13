
import fsspec
import pyarrow.parquet as pq

url = (
    "https://huggingface.co/datasets/"
    "beachside1234/FNSPID/resolve/main/"
    "Stock_news/All_external.parquet"
)

with fsspec.open(url, "rb", block_size=1024 * 1024) as file:
    pf = pq.ParquetFile(file)
    metadata = pf.metadata

    print("Total row groups:", metadata.num_row_groups)
    print("\nROW GROUP DATE RANGES\n")

    for i in range(metadata.num_row_groups):
        group = metadata.row_group(i)

        date_col = None
        ticker_col = None

        for j in range(group.num_columns):
            col = group.column(j)

            if col.path_in_schema == "Date":
                date_col = col

            elif col.path_in_schema == "Stock_symbol":
                ticker_col = col

        date_stats = date_col.statistics if date_col else None
        ticker_stats = ticker_col.statistics if ticker_col else None

        if date_stats:
            date_min = date_stats.min
            date_max = date_stats.max
        else:
            date_min = date_max = "Unavailable"

        if ticker_stats:
            ticker_min = ticker_stats.min
            ticker_max = ticker_stats.max
        else:
            ticker_min = ticker_max = "Unavailable"

        print(
            f"Group {i:02d} | "
            f"Rows: {group.num_rows:>8} | "
            f"Date: {date_min} -> {date_max} | "
            f"Ticker: {ticker_min} -> {ticker_max}"
        )

