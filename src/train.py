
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
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)
import argparse

# Project paths and configuration

PROJECT_DIR = Path(__file__).resolve().parents[1]

def parse_arguments():
    """Parse input and output paths for local or Azure ML execution."""

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input-data",
        type=str,
        default=str(
            PROJECT_DIR
            / "data"
            / "github_CICD_pipeline_failures.csv"
        ),
        help="Path to the raw GitHub Actions CSV dataset."
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(PROJECT_DIR / "models"),
        help="Directory for saving the trained model artefact."
    )

    return parser.parse_args()

RAW_DATA_PATH = (
    PROJECT_DIR
    / "data"
    / "github_CICD_pipeline_failures.csv"
)

MODEL_DIR = PROJECT_DIR / "models"

MODEL_PATH = MODEL_DIR / "cicd_failure_model.joblib"


# Dataset reconstruction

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



# Chronological data splitting


def split_data(model_df):
    """Split records chronologically into training, validation and test data."""

    ordered_df = model_df.sort_values(
        by="created_at"
    ).copy()

    # Calculate chronological split positions.
    train_end = int(len(ordered_df) * 0.60)
    validation_end = int(len(ordered_df) * 0.80)

    train_df = ordered_df.iloc[:train_end].copy()

    validation_df = ordered_df.iloc[
        train_end:validation_end
    ].copy()

    test_df = ordered_df.iloc[
        validation_end:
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

    X_test = test_df[features].copy()
    y_test = test_df["target"].copy()

    # Handle missing branch names consistently.
    for dataset in [X_train, X_validation, X_test]:
        dataset["head_branch"] = (
            dataset["head_branch"].fillna("Unknown")
        )

    print("\nChronological split:")
    print("Training records:", len(X_train))
    print("Validation records:", len(X_validation))
    print("Test records:", len(X_test))

    print("\nFailure rates:")
    print("Training:", round(y_train.mean() * 100, 2), "%")
    print("Validation:", round(y_validation.mean() * 100, 2), "%")
    print("Test:", round(y_test.mean() * 100, 2), "%")

    return (
        X_train,
        y_train,
        X_validation,
        y_validation,
        X_test,
        y_test,
        features
    )


# Preprocessing pipeline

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



# Model training and threshold selection


def train_model(X_train, y_train, X_validation, y_validation):
    """Compare candidate models and select the best using validation F1."""

    models = {
        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced",
            max_depth=20,
            min_samples_leaf=10,
            random_state=42
        ),

        "Logistic Regression": LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=42
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced",
            max_depth=20,
            min_samples_leaf=10,
            random_state=42,
            n_jobs=-1
        )
    }

    results = []
    best_f1 = -1
    best_model = None
    best_threshold = 0.5
    best_model_name = None

    for model_name, classifier in models.items():

        print(f"\nTraining {model_name}...")

        model_pipeline = Pipeline([
            ("preprocessor", create_preprocessor()),
            ("classifier", classifier)
        ])

        model_pipeline.fit(X_train, y_train)

        validation_probabilities = (
            model_pipeline.predict_proba(X_validation)[:, 1]
        )

        thresholds = np.unique(validation_probabilities)

        model_best_f1 = -1
        model_best_threshold = 0.5

        for threshold in thresholds:

            predictions = (
                validation_probabilities >= threshold
            ).astype(int)

            score = f1_score(
                y_validation,
                predictions,
                zero_division=0
            )

            if score > model_best_f1:
                model_best_f1 = score
                model_best_threshold = float(threshold)

        results.append({
            "model": model_name,
            "validation_f1": model_best_f1,
            "threshold": model_best_threshold
        })

        print(
            f"{model_name} validation F1: "
            f"{model_best_f1:.4f}"
        )

        if model_best_f1 > best_f1:
            best_f1 = model_best_f1
            best_model = model_pipeline
            best_threshold = model_best_threshold
            best_model_name = model_name

    results_df = pd.DataFrame(results)

    print("\nModel comparison:")
    print(results_df.to_string(index=False))

    print("\nSelected model:", best_model_name)
    print("Selected threshold:", round(best_threshold, 4))
    print("Selected validation F1:", round(best_f1, 4))

    return (
        best_model,
        best_threshold,
        float(best_f1),
        best_model_name,
        results_df
    )


# Save production model artefact

def save_model(model_pipeline, threshold, model_name):
    """Save the selected fitted model and classification threshold."""

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model_artifact = {
        "pipeline": model_pipeline,
        "threshold": float(threshold),
        "model_name": model_name,
        "model_version": "2.0"
    }

    joblib.dump(model_artifact, MODEL_PATH)

    print("\nProduction model artefact saved.")
    print("Model:", model_name)
    print("Location:", MODEL_PATH)
# Main training workflow


def main():
    global RAW_DATA_PATH, MODEL_DIR, MODEL_PATH

    args = parse_arguments()

    RAW_DATA_PATH = Path(args.input_data)
    MODEL_DIR = Path(args.output_dir)
    MODEL_PATH = MODEL_DIR / "cicd_failure_model.joblib"

    # Use Azure ML's managed MLflow tracking connection
    mlflow.set_experiment("CI-CD-Failure-Prediction")

    with mlflow.start_run() as run:

        print("MLflow run started:", run.info.run_id)

        # Reconstruct the modelling dataset
        model_df = load_and_prepare_data()

        # Create chronological training, validation and test sets
        (
            X_train,
            y_train,
            X_validation,
            y_validation,
            X_test,
            y_test,
            features
        ) = split_data(model_df)

        # Record experiment configuration
        mlflow.log_params({
            "split_strategy": "chronological",
            "training_records": len(X_train),
            "validation_records": len(X_validation),
            "test_records": len(X_test),
            "feature_count": len(features),
            "candidate_models": "Decision Tree, Logistic Regression, Random Forest",
            "random_state": 42
        })

        # Compare candidate models using training and validation data
        (
            model_pipeline,
            threshold,
            validation_f1,
            model_name,
            comparison_results
        ) = train_model(
            X_train,
            y_train,
            X_validation,
            y_validation
        )

        # Save the selected model
        save_model(model_pipeline, threshold, model_name)

        # Record selected model and comparison results
        mlflow.log_param("selected_model", model_name)

        for _, row in comparison_results.iterrows():
            mlflow.log_metric(
                f"validation_f1_{row['model'].lower().replace(' ', '_')}",
                float(row["validation_f1"])
            )

        mlflow.log_metric("validation_f1", validation_f1)
        mlflow.log_metric("selected_threshold", threshold)

        # Evaluate the selected model once on the independent test set
        test_probabilities = (
            model_pipeline.predict_proba(X_test)[:, 1]
        )

        test_predictions = (
            test_probabilities >= threshold
        ).astype(int)

        test_precision = precision_score(
            y_test, test_predictions, zero_division=0
        )

        test_recall = recall_score(
            y_test, test_predictions, zero_division=0
        )

        test_f1 = f1_score(
            y_test, test_predictions, zero_division=0
        )

        test_pr_auc = average_precision_score(
            y_test, test_probabilities
        )

        test_confusion_matrix = confusion_matrix(
            y_test, test_predictions
        )

        print("\nIndependent test-set results:")
        print("Precision:", round(test_precision, 4))
        print("Recall:", round(test_recall, 4))
        print("F1:", round(test_f1, 4))
        print("PR-AUC:", round(test_pr_auc, 4))
        print("\nConfusion matrix:")
        print(test_confusion_matrix)

        print("\nClassification report:")
        print(classification_report(
            y_test,
            test_predictions,
            zero_division=0
        ))

        # Record independent test-set metrics
        mlflow.log_metrics({
            "test_precision": test_precision,
            "test_recall": test_recall,
            "test_f1": test_f1,
            "test_pr_auc": test_pr_auc
        })

        # Save the model artefact to MLflow
        mlflow.log_artifact(
            str(MODEL_PATH),
            artifact_path=f"model-{run.info.run_id}"
        )

        print("\nModel artefact logged successfully.")
        print("Selected model:", model_name)
        print("Validation F1:", round(validation_f1, 4))
        print("Test F1:", round(test_f1, 4))
        print("Run ID:", run.info.run_id)

        print("\nMLflow logging completed.")


if __name__ == "__main__":
    main()
