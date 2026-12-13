
import fsspec
import pyarrow.parquet as pq

url = (
    "https://huggingface.co/datasets/"
    "beachside1234/FNSPID/resolve/main/"
    "Stock_news/All_external.parquet"
)

print("Connecting to remote Parquet file...")

try:
    with fsspec.open(
        url,
        "rb",
        block_size=1024 * 1024
    ) as file:

        parquet_file = pq.ParquetFile(file)

        metadata = parquet_file.metadata

        print("\n--- DATASET INFORMATION ---")
        print("Total rows:", metadata.num_rows)
        print("Row groups:", metadata.num_row_groups)
        print("Columns:", parquet_file.schema.names)

        print("\n--- SCHEMA ---")
        print(parquet_file.schema)

        print("\n--- ROW GROUP DETAILS ---")

        for i in range(min(metadata.num_row_groups, 10)):
            group = metadata.row_group(i)

            print(f"\nRow Group {i}")
            print("Rows:", group.num_rows)

            for j in range(group.num_columns):
                column = group.column(j)

                if column.statistics:
                    print(
                        column.path_in_schema,
                        "Min:", column.statistics.min,
                        "Max:", column.statistics.max
                    )

except Exception as e:
    print("\nERROR:", repr(e))
