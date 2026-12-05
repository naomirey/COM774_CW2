
"""
Production prediction module for CI/CD workflow failure prediction.
"""

import joblib
import pandas as pd
from pathlib import Path


# Locate the project directory
PROJECT_DIR = Path(__file__).resolve().parents[1]

# Locate the saved model
MODEL_PATH = PROJECT_DIR / "models" / "cicd_failure_model.joblib"


def load_model():
    """Load the saved model artefact."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model artefact not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


def predict_failure(input_data: pd.DataFrame) -> dict:
    """
    Predict whether a CI/CD workflow will fail.

    Parameters
    ----------
    input_data : pandas.DataFrame
        Workflow features in the format expected by the model.

    Returns
    -------
    dict
        Predicted class, failure probability and threshold.
    """

    if not isinstance(input_data, pd.DataFrame):
        raise TypeError("input_data must be a pandas DataFrame.")

    if len(input_data) != 1:
        raise ValueError("Exactly one workflow record is expected.")

    artifact = load_model()

    pipeline = artifact["pipeline"]
    threshold = artifact["threshold"]

    probabilities = pipeline.predict_proba(input_data)[:, 1]

    prediction = int(probabilities[0] >= threshold)

    return {
        "prediction": prediction,
        "failure_probability": float(probabilities[0]),
        "threshold": float(threshold)
    }
