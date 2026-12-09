
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
)

from train import load_and_prepare_data, split_data


# Reconstruct the same chronological validation set used during training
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

# Load the selected model without retraining it
project_dir = Path(__file__).resolve().parents[1]
model_path = project_dir / "models" / "cicd_failure_model.joblib"

artifact = joblib.load(model_path)
pipeline = artifact["pipeline"]
selected_threshold = artifact["threshold"]

# Calculate failure probabilities for the validation records
probabilities = pipeline.predict_proba(X_validation)[:, 1]

# Compare several possible decision thresholds
thresholds = [
    0.20, 0.30, 0.40, 0.50,
    0.60, 0.70, 0.80,
    selected_threshold,
]

results = []

for threshold in thresholds:
    predictions = (probabilities >= threshold).astype(int)

    results.append({
        "threshold": threshold,
        "precision": precision_score(
            y_validation, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_validation, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_validation, predictions, zero_division=0
        ),
        "predicted_failures": int(predictions.sum()),
    })

results_df = pd.DataFrame(results)
results_df = results_df.sort_values("threshold")

print("\nValidation threshold comparison:")
print(results_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

print(f"\nCurrently selected threshold: {selected_threshold:.4f}")
