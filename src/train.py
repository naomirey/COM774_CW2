
"""
Training module for the CI/CD workflow failure prediction model.

Reconstructs the modelling dataset, performs a chronological
train/validation split, trains the selected Decision Tree,
optimises its classification threshold using validation data,
and saves the production model artefact.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import mlflow

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
    FunctionTransformer
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score


# --------------------------------------------------
# Project paths and configuration
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[1]

RAW_DATA_PATH = (
    PROJECT_DIR
    / "data"
    / "github_CICD_pipeline_failures.csv"
)

MODEL_DIR = PROJECT_DIR / "models"

MODEL_PATH = MODEL_DIR / "cicd_failure_model.joblib"


# --------------------------------------------------
# Dataset reconstruction
# --------------------------------------------------

def load_and_prepare_data():
    """Load the raw dataset and reconstruct the modelling cohort."""

    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Raw dataset not found: {RAW_DATA_PATH}"
        )

    df = pd.read_csv(RAW_DATA_PATH, low_memory=False)

    # Clean outcome labels
    df["conclusion_clean"] = (
        df["conclusion"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    success_labels = ["success", "passed"]

    failure_labels = [
        "failure",
        "failed",
        "errored",
        "startup_failure"
    ]

    df["target"] = pd.NA

    df.loc[
        df["conclusion_clean"].isin(success_labels),
        "target"
    ] = 0

    df.loc[
        df["conclusion_clean"].isin(failure_labels),
        "target"
    ] = 1

    # Convert workflow creation dates
    df["created_at"] = pd.to_datetime(
        df["created_at"],
        utc=True,
        errors="coerce"
    )

    # Retain records with recognised outcomes
    model_df = df[df["target"].notna()].copy()

    # Require complete metadata
    required_metadata = [
        "event",
        "num_parents",
        "is_merge",
        "time_since_last_commit",
        "run_attempt"
    ]

    model_df = model_df.dropna(
        subset=required_metadata
    ).copy()

    # Retain 2025 and 2026 records
    model_df = model_df[
        model_df["created_at"].dt.year.isin([2025, 2026])
    ].copy()

    # Exclude February 2025
    model_df = model_df[
        model_df["created_at"].dt.strftime("%Y-%m") != "2025-02"
    ].copy()

    model_df["target"] = model_df["target"].astype(int)

    # Create code churn
    model_df["code_churn"] = (
        model_df["additions"] + model_df["deletions"]
    )

    print("Modelling dataset reconstructed.")
    print("Records:", len(model_df))
    print("Failure rate:", round(model_df["target"].mean() * 100, 2), "%")

    return model_df


# --------------------------------------------------
# Chronological data splitting
# --------------------------------------------------

def split_data(model_df):
    """Split records chronologically into training and validation data."""

    ordered_df = model_df.sort_values(
        by="created_at"
    ).copy()

    train_end = ordered_df["created_at"].quantile(0.60)
    validation_end = ordered_df["created_at"].quantile(0.80)

    train_df = ordered_df[
        ordered_df["created_at"] < train_end
    ].copy()

    validation_df = ordered_df[
        (ordered_df["created_at"] >= train_end)
        & (ordered_df["created_at"] < validation_end)
    ].copy()

    features = [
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

    X_train = train_df[features].copy()
    y_train = train_df["target"].copy()

    X_validation = validation_df[features].copy()
    y_validation = validation_df["target"].copy()

    # Handle missing branch names consistently
    for dataset in [X_train, X_validation]:
        dataset["head_branch"] = (
            dataset["head_branch"].fillna("Unknown")
        )

    print("\nChronological split:")
    print("Training records:", len(X_train))
    print("Validation records:", len(X_validation))

    return X_train, y_train, X_validation, y_validation, features


# --------------------------------------------------
# Preprocessing pipeline
# --------------------------------------------------

def create_preprocessor():
    """Create the preprocessing transformations used in model development."""

    categorical_features = [
        "repo",
        "event",
        "head_branch"
    ]

    log_features = [
        "additions",
        "deletions",
        "code_churn",
        "files_modified",
        "msg_len",
        "time_since_last_commit"
    ]

    other_numeric_features = [
        "num_parents",
        "is_merge",
        "run_number"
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

    preprocessor = ColumnTransformer(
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

    return preprocessor


# --------------------------------------------------
# Model training and threshold selection
# --------------------------------------------------

def train_model(X_train, y_train, X_validation, y_validation):
    """Train the Decision Tree and select its threshold using validation data."""

    model_pipeline = Pipeline([
        ("preprocessor", create_preprocessor()),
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

    print("\nTraining Decision Tree...")

    model_pipeline.fit(X_train, y_train)

    print("Training completed.")

    # Calculate validation failure probabilities
    validation_probabilities = (
        model_pipeline.predict_proba(X_validation)[:, 1]
    )

    # Search for the threshold producing the highest validation F1
    thresholds = np.unique(validation_probabilities)

    threshold_results = []

    for threshold in thresholds:

        predictions = (
            validation_probabilities >= threshold
        ).astype(int)

        score = f1_score(
            y_validation,
            predictions,
            zero_division=0
        )

        threshold_results.append({
            "threshold": threshold,
            "f1": score
        })

    threshold_df = pd.DataFrame(threshold_results)

    best_row = threshold_df.loc[
        threshold_df["f1"].idxmax()
    ]

    best_threshold = float(best_row["threshold"])

    print("\nBest validation threshold:", round(best_threshold, 4))
    print("Validation F1:", round(best_row["f1"], 4))

    return model_pipeline, best_threshold, float(best_row["f1"])


# --------------------------------------------------
# Save production model artefact
# --------------------------------------------------

def save_model(model_pipeline, threshold):
    """Save the fitted pipeline and selected threshold."""

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model_artifact = {
        "pipeline": model_pipeline,
        "threshold": float(threshold),
        "model_name": "Decision Tree",
        "model_version": "1.0"
    }

    joblib.dump(model_artifact, MODEL_PATH)

    print("\nProduction model artefact saved.")
    print("Location:", MODEL_PATH)


# --------------------------------------------------
# Main training workflow
# --------------------------------------------------


def main():

    # Configure SQLite as the MLflow tracking backend
    mlflow.set_tracking_uri("sqlite:///mlflow.db")

    # Set up the MLflow experiment
    mlflow.set_experiment("CI-CD-Failure-Prediction")

    with mlflow.start_run() as run:

        print("MLflow run started:", run.info.run_id)

        # Reconstruct the modelling dataset
        model_df = load_and_prepare_data()

        # Create chronological training and validation sets
        (
            X_train,
            y_train,
            X_validation,
            y_validation,
            features
        ) = split_data(model_df)

        # Record model configuration
        mlflow.log_params({
            "model_type": "DecisionTreeClassifier",
            "max_depth": 20,
            "min_samples_leaf": 10,
            "class_weight": "balanced",
            "random_state": 42,
            "split_strategy": "chronological",
            "training_records": len(X_train),
            "validation_records": len(X_validation),
            "feature_count": len(features)
        })

        # Train the model and optimise its threshold
        (
            model_pipeline,
            threshold,
            validation_f1
        ) = train_model(
            X_train,
            y_train,
            X_validation,
            y_validation
        )

        # Save the production model
        save_model(model_pipeline, threshold)

        # Record the selected threshold
        mlflow.log_param(
            "selected_threshold",
            threshold
        )

        # Record validation performance
        mlflow.log_metric(
            "validation_f1",
            validation_f1
        )

        # Record the model artefact in MLflow
        mlflow.log_artifact(
            str(MODEL_PATH),
            artifact_path="model"
        )
        # Log and register the trained model with MLflow
        mlflow.sklearn.log_model(
        sk_model=model_pipeline,
        name="cicd_failure_model",
        registered_model_name="CICD-Failure-Prediction",
        serialization_format="skops",
        skops_trusted_types=["sklearn.tree._tree.Tree"]
        )

        print("Model registered with MLflow.")

        print("\nMLflow logging completed.")
        print("Validation F1:", round(validation_f1, 4))
        print("Run ID:", run.info.run_id)


if __name__ == "__main__":
    main()



if __name__ == "__main__":
    main()
