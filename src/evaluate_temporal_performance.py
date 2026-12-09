
from pathlib import Path

import joblib
import pandas as pd

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
)


# Reconstruct the dataset and chronological split
from train import load_and_prepare_data, split_data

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


# Reconstruct the chronological test dates
ordered_df = model_df.sort_values(by="created_at").copy()

train_end = int(len(ordered_df) * 0.60)
validation_end = int(len(ordered_df) * 0.80)

test_df = ordered_df.iloc[validation_end:].copy().reset_index(drop=True)


# Load the selected model
project_dir = Path(__file__).resolve().parents[1]
model_path = project_dir / "models" / "cicd_failure_model.joblib"

artifact = joblib.load(model_path)

pipeline = artifact["pipeline"]
threshold = artifact["threshold"]


# Generate predictions on the untouched test set
probabilities = pipeline.predict_proba(X_test)[:, 1]
predictions = (probabilities >= threshold).astype(int)

# Prepare results in chronological order
results = pd.DataFrame({
    "date": pd.to_datetime(test_df["created_at"]).reset_index(drop=True),
    "actual": y_test.to_numpy(),
    "prediction": predictions,
    "failure_probability": probabilities,
})

# Divide the test records into four chronological periods
results["period"] = pd.qcut(
    range(len(results)),
    q=4,
    labels=["Period 1", "Period 2", "Period 3", "Period 4"],
)

# Calculate performance for each period
summary = []

for period, group in results.groupby("period", observed=True):

    summary.append({
        "period": str(period),
        "start_date": group["date"].min().date(),
        "end_date": group["date"].max().date(),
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
            group["actual"], group["failure_probability"]
        ),
    })

summary_df = pd.DataFrame(summary)

print("\nTest-set performance across chronological periods:")
print(
    summary_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print(f"\nModel threshold: {threshold:.4f}")
print(f"Total test records: {len(results)}")
print(
    f"Test period: {results['date'].min().date()} "
    f"to {results['date'].max().date()}"
)
