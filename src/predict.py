"""
Production prediction module for CI/CD workflow failure prediction.
"""

import joblib
import numpy as np
import pandas as pd
from pathlib import Path


# Locate the project directory
PROJECT_DIR = Path(__file__).resolve().parents[1]

# Locate the saved model
MODEL_PATH = PROJECT_DIR / "models" / "cicd_failure_model.joblib"


def load_model():
    """
    Load the saved model artefact.
    """

    artifact = joblib.load(MODEL_PATH)

    return artifact


def predict_failure(input_data):
    """
    Predict whether a CI/CD workflow will fail.

    Parameters
    ----------
    input_data : pandas.DataFrame
        Workflow features in the format expected by the model.

    Returns
    -------
    dict
        Predicted class and failure probability.
    """

    artifact = load_model()

    pipeline = artifact["pipeline"]
    threshold = artifact["threshold"]

    probabilities = pipeline.predict_proba(input_data)[:, 1]

    predictions = (probabilities >= threshold).astype(int)

    return {
        "prediction": int(predictions[0]),
        "failure_probability": float(probabilities[0]),
        "threshold": float(threshold)
    }