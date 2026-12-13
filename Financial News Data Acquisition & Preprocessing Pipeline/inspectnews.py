
from huggingface_hub import HfApi

REPO = "beachside1234/FNSPID"

api = HfApi()

files = api.list_repo_files(
    repo_id=REPO,
    repo_type="dataset"
)

print("News-related files:\n")

for file in files:
    if "stock_news" in file.lower() or "all_external" in file.lower():
        print(file)

