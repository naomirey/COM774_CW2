
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
    FunctionTransformer,
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
)

from train import load_and_prepare_data, split_data


# Reconstruct the existing chronological training and validation split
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


# Load the existing model, which includes repository identity
project_dir = Path(__file__).resolve().parents[1]
model_path = project_dir / "models" / "cicd_failure_model.joblib"

artifact = joblib.load(model_path)
existing_pipeline = artifact["pipeline"]


# Create an alternative preprocessor without the repository feature
categorical_features = [
    "event",
    "head_branch",
]

log_features = [
    "additions",
    "deletions",
    "code_churn",
    "files_modified",
    "msg_len",
    "time_since_last_commit",
]

other_numeric_features = [
    "num_parents",
    "is_merge",
    "run_number",
]

log_pipeline = Pipeline([
    (
        "log",
        FunctionTransformer(
            np.log1p,
            feature_names_out="one-to-one"
        )
    ),
    ("scaler", StandardScaler())
])

numeric_pipeline = Pipeline([
    ("scaler", StandardScaler())
])

preprocessor_without_repo = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "log_numeric",
            log_pipeline,
            log_features
        ),
        (
            "numeric",
            numeric_pipeline,
            other_numeric_features
        )
    ]
)


# Use the same Decision Tree configuration as the original model
model_without_repo = Pipeline([
    ("preprocessor", preprocessor_without_repo),
    (
        "classifier",
        DecisionTreeClassifier(
            class_weight="balanced",
            max_depth=20,
            min_samples_leaf=10,
            random_state=42
        )
    )
])


# Train the alternative model on the same training records
print("\nTraining Decision Tree without repository identity...")

model_without_repo.fit(X_train, y_train)


# Select the best threshold using validation data only
def evaluate_model(name, pipeline, X, y):
    probabilities = pipeline.predict_proba(X)[:, 1]

    thresholds = np.unique(probabilities)

    scores = [
        f1_score(
            y,
            (probabilities >= threshold).astype(int),
            zero_division=0
        )
        for threshold in thresholds
    ]

    best_index = int(np.argmax(scores))
    best_threshold = float(thresholds[best_index])

    predictions = (probabilities >= best_threshold).astype(int)

    return {
        "model": name,
        "threshold": best_threshold,
        "precision": precision_score(
            y, predictions, zero_division=0
        ),
        "recall": recall_score(
            y, predictions, zero_division=0
        ),
        "validation_f1": f1_score(
            y, predictions, zero_division=0
        ),
    }


# Compare both models on exactly the same validation records
results = []

results.append(
    evaluate_model(
        "Decision Tree with repository",
        existing_pipeline,
        X_validation,
        y_validation
    )
)

results.append(
    evaluate_model(
        "Decision Tree without repository",
        model_without_repo,
        X_validation,
        y_validation
    )
)

comparison = pd.DataFrame(results)

print("\nValidation comparison:")
print(
    comparison.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nExperiment completed.")
print("The independent test set has not been used.")


# Compare performance on known and unseen validation repositories

training_repositories = set(
    X_train["repo"].dropna().astype(str).unique()
)

validation_repositories = X_validation["repo"].astype(str)

known_mask = (
    validation_repositories.isin(training_repositories)
    & X_validation["repo"].notna()
).to_numpy()

unseen_mask = ~known_mask

groups = {
    "Known repositories": known_mask,
    "Unseen repositories": unseen_mask,
}

print("\nValidation repository familiarity:")
print(f"Known repository records: {int(known_mask.sum())}")
print(f"Unseen repository records: {int(unseen_mask.sum())}")

if unseen_mask.sum() == 0:
    print("\nNo unseen repositories occur in the validation set.")
    print("A known-versus-unseen validation comparison cannot be calculated.")

else:
    group_results = []

    for model_name, pipeline in [
        ("With repository", existing_pipeline),
        ("Without repository", model_without_repo),
    ]:
        comparison_name = (
            "Decision Tree with repository"
            if model_name == "With repository"
            else "Decision Tree without repository"
        )

        threshold = float(
            comparison.loc[
                comparison["model"] == comparison_name,
                "threshold"
            ].iloc[0]
        )

        probabilities = pipeline.predict_proba(X_validation)[:, 1]
        predictions = (probabilities >= threshold).astype(int)

        for group_name, mask in groups.items():
            actual = y_validation.to_numpy()[mask]
            predicted = predictions[mask]

            if len(actual) == 0:
                continue

            group_results.append({
                "model": model_name,
                "group": group_name,
                "records": len(actual),
                "precision": precision_score(
                    actual, predicted, zero_division=0
                ),
                "recall": recall_score(
                    actual, predicted, zero_division=0
                ),
                "f1": f1_score(
                    actual, predicted, zero_division=0
                ),
            })

    print(
        pd.DataFrame(group_results).to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )
