
import json
import pandas as pd
from pathlib import Path

DATA_PATH = Path("../data/github_CICD_pipeline_failures.csv")

FEATURES = [
    "repo",
    "event",
    "head_branch",
    "additions",
    "deletions",
    "code_churn",
    "files_modified",
    "msg_len",
    "num_parents",
    "is_merge",
    "time_since_last_commit",
    "run_number"
]

# Load the original dataset
df = pd.read_csv(DATA_PATH)

# Recreate the code_churn feature
df["code_churn"] = df["additions"] + df["deletions"]

# Keep records with all required input features
sample_df = df[FEATURES].dropna().head(1).copy()

if sample_df.empty:
    raise ValueError("No complete workflow record was found.")

# Match the training pipeline's missing-branch handling
sample_df["head_branch"] = (
    sample_df["head_branch"].fillna("Unknown")
)

# Build the Azure endpoint request
payload = {
    "data": json.loads(sample_df.to_json(orient="records"))
}

output_path = Path("sample-request.json")

with open(output_path, "w", encoding="utf-8") as file:
    json.dump(payload, file, indent=4)

print("Test request created successfully.")
print(f"Saved to: {output_path.resolve()}")
print(json.dumps(payload, indent=4))
