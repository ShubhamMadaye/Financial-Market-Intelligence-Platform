import requests

url = "https://datasets-server.huggingface.co/parquet"

params = {"dataset": "beachside1234/FNSPID"}

response = requests.get(url, params=params, timeout=60)
response.raise_for_status()

files = response.json()["parquet_files"]

files = sorted(files, key=lambda x: x["size"])

print("Total Parquet files:", len(files))
print("\n15 smallest files:\n")

for f in files[:15]:
    print(
        f["filename"],
        "|",
        round(f["size"] / (1024 * 1024), 2),
        "MB"
    )

print("\nTotal dataset size:",
      round(sum(f["size"] for f in files) / (1024**3), 2),
      "GB")