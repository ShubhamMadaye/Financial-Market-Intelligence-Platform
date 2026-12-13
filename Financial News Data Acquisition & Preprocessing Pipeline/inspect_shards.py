
import requests
import json

url = "https://datasets-server.huggingface.co/parquet"

response = requests.get(
    url,
    params={"dataset": "beachside1234/FNSPID"},
    timeout=60
)
response.raise_for_status()

data = response.json()

print("Number of files:", len(data["parquet_files"]))

for item in data["parquet_files"][:5]:
    print("\n--- FILE METADATA ---")
    print(json.dumps(item, indent=2))

