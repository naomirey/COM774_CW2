
import json
import pandas as pd
from pathlib import Path

DATA_PATH = Path("../data/github_CICD_pipeline_failures.csv")

FEATURES = [
    "repo", "event", "head_branch", "additions", "deletions",
    "code_churn", "files_modified", "msg_len", "num_parents",
    "is_merge", "time_since_last_commit", "run_number"
]

df = pd.read_csv(DATA_PATH)

# Recreate the feature used during model training.
df["code_churn"] = df["additions"] + df["deletions"]

# Select a genuine failure with all required features present.
failed = df[
    df["conclusion"].isin(
        ["failure", "failed", "errored", "startup_failure"]
    )
].dropna(subset=FEATURES).copy()

if failed.empty:
    raise ValueError("No complete failed workflow records found.")

sample = failed.iloc[0]

payload = {
    "data": [
        {
            "repo": str(sample["repo"]),
            "event": str(sample["event"]),
            "head_branch": str(sample["head_branch"]),
            "additions": int(sample["additions"]),
            "deletions": int(sample["deletions"]),
            "code_churn": int(sample["code_churn"]),
            "files_modified": int(sample["files_modified"]),
            "msg_len": int(sample["msg_len"]),
            "num_parents": float(sample["num_parents"]),
            "is_merge": int(sample["is_merge"]),
            "time_since_last_commit": float(sample["time_since_last_commit"]),
            "run_number": float(sample["run_number"])
        }
    ]
}

output_path = Path("failure-sample-request.json")

with open(output_path, "w", encoding="utf-8") as file:
    json.dump(payload, file, indent=4)

print("Actual conclusion:", sample["conclusion"])
print("Repository:", sample["repo"])
print("Request saved to:", output_path)
print(json.dumps(payload, indent=4))
