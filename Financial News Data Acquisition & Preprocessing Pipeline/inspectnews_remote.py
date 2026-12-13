
import requests

url = (
    "https://huggingface.co/datasets/"
    "beachside1234/FNSPID/resolve/main/"
    "Stock_news/All_external.parquet"
)

response = requests.get(
    url,
    headers={"Range": "bytes=0-1023"},
    stream=True,
    timeout=30
)

print("Status:", response.status_code)
print("Content-Range:", response.headers.get("Content-Range"))
print("Content-Length:", response.headers.get("Content-Length"))
print("Content-Type:", response.headers.get("Content-Type"))

response.close()
