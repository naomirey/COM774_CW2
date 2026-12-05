
"""
Tests for the production prediction module.
"""

import unittest
import pandas as pd

from src.predict import load_model, predict_failure


class TestPrediction(unittest.TestCase):

    def test_model_loads_successfully(self):
        """Check that the production model can be loaded."""

        artifact = load_model()

        self.assertIn("pipeline", artifact)
        self.assertIn("threshold", artifact)
        self.assertEqual(
            artifact["model_name"],
            "Decision Tree"
        )

    def test_prediction_returns_expected_fields(self):
        """Check that a prediction returns the expected information."""

        artifact = load_model()

        # Create a representative workflow record.
        # These are example inputs for testing, not real observations.
        example = pd.DataFrame([{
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

        result = predict_failure(example)

        self.assertIn("prediction", result)
        self.assertIn("failure_probability", result)
        self.assertIn("threshold", result)

        self.assertIn(result["prediction"], [0, 1])

        self.assertGreaterEqual(
            result["failure_probability"], 0
        )

        self.assertLessEqual(
            result["failure_probability"], 1
        )

        self.assertAlmostEqual(
            result["threshold"],
            artifact["threshold"]
        )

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
