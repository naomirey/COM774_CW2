
from pathlib import Path

import joblib
import pandas as pd

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
)

from train import load_and_prepare_data, split_data


# Reconstruct the same chronological split
model_df = load_and_prepare_data()

(
    X_train,
    y_train,
    X_validation,
    y_validation,
    X_test,
    y_test,
    features,
) = split_data(model_df)


# Load the selected model
project_dir = Path(__file__).resolve().parents[1]
model_path = project_dir / "models" / "cicd_failure_model.joblib"

artifact = joblib.load(model_path)
pipeline = artifact["pipeline"]
threshold = artifact["threshold"]


# Generate predictions on the test set
probabilities = pipeline.predict_proba(X_test)[:, 1]
predictions = (probabilities >= threshold).astype(int)


# Identify repositories not present in training
training_repositories = set(
    X_train["repo"].dropna().astype(str).unique()
)

test_repositories = X_test["repo"].fillna("Missing").astype(str)

unseen_mask = ~test_repositories.isin(training_repositories)

results = pd.DataFrame({
    "actual": y_test.to_numpy(),
    "prediction": predictions,
    "probability": probabilities,
    "repository_group": [
        "Unseen repository" if unseen else "Known repository"
        for unseen in unseen_mask
    ],
})


# Calculate performance separately for each group
summary = []

for group_name, group in results.groupby("repository_group"):

    summary.append({
        "group": group_name,
        "records": len(group),
        "actual_failures": int(group["actual"].sum()),
        "failure_rate": group["actual"].mean(),
        "precision": precision_score(
            group["actual"], group["prediction"], zero_division=0
        ),
        "recall": recall_score(
            group["actual"], group["prediction"], zero_division=0
        ),
        "f1": f1_score(
            group["actual"], group["prediction"], zero_division=0
        ),
        "pr_auc": average_precision_score(
            group["actual"], group["probability"]
        ),
    })


summary_df = pd.DataFrame(summary)

print("\nPerformance by repository familiarity:")
print(
    summary_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print(f"\nDecision threshold: {threshold:.4f}")
print(f"Unseen repository records: {int(unseen_mask.sum())}")
print(f"Known repository records: {int((~unseen_mask).sum())}")
