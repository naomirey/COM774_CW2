
"""
Tests for the production prediction module.
"""

import unittest
from unittest.mock import patch, MagicMock

import pandas as pd
import numpy as np

from src.predict import predict_failure


class TestPrediction(unittest.TestCase):

    def setUp(self):
        """Create a mock model for prediction tests."""

        self.mock_pipeline = MagicMock()
        self.mock_pipeline.predict_proba.return_value = np.array([[0.2, 0.8]])

        self.mock_artifact = {
            "pipeline": self.mock_pipeline,
            "threshold": 0.5,
            "model_name": "Decision Tree",
            "model_version": "1"
        }

        self.example = pd.DataFrame([{
            "repo": "denoland/deno",
            "event": "push",
            "head_branch": "main",
            "additions": 10,
            "deletions": 5,
            "code_churn": 15,
            "files_modified": 2,
            "msg_len": 50,
            "num_parents": 1,
            "is_merge": 0,
            "time_since_last_commit": 3600,
            "run_number": 100
        }])

    @patch("src.predict.load_model")
    def test_prediction_returns_expected_fields(self, mock_load_model):
        """Check that a prediction returns the expected information."""

        mock_load_model.return_value = self.mock_artifact

        result = predict_failure(self.example)

        self.assertIn("prediction", result)
        self.assertIn("failure_probability", result)
        self.assertIn("threshold", result)

        self.assertEqual(result["prediction"], 1)
        self.assertEqual(result["failure_probability"], 0.8)
        self.assertEqual(result["threshold"], 0.5)

    @patch("src.predict.load_model")
    def test_prediction_below_threshold(self, mock_load_model):
        """Check that probabilities below the threshold predict success."""

        self.mock_pipeline.predict_proba.return_value = np.array([[0.8, 0.2]])
        mock_load_model.return_value = self.mock_artifact

        result = predict_failure(self.example)

        self.assertEqual(result["prediction"], 0)

    def test_invalid_input_type(self):
        """Check that non-DataFrame input is rejected."""

        with self.assertRaises(TypeError):
            predict_failure({"repo": "denoland/deno"})

    def test_multiple_records_are_rejected(self):
        """Check that multiple records are rejected."""

        example = pd.DataFrame([
            {"repo": "denoland/deno"},
            {"repo": "facebook/react"}
        ])

        with self.assertRaises(ValueError):
            predict_failure(example)


if __name__ == "__main__":
    unittest.main()
