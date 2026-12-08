
"""
Integration tests for the CI/CD failure prediction training pipeline.
"""

import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import numpy as np

from src import train


class TestTrainingPipeline(unittest.TestCase):

    """Tests for the model training workflow."""

    
    def test_split_data_preserves_chronological_order(self):
        """Check that training data precedes validation data."""

        dates = pd.date_range(
            start="2025-01-01",
            periods=10,
            freq="D"
        )

        model_df = pd.DataFrame({
            "created_at": dates,
            "target": [0, 0, 1, 0, 0, 1, 0, 0, 1, 0],
            "repo": ["example/repo"] * 10,
            "event": ["push"] * 10,
            "head_branch": ["main"] * 10,
            "additions": range(10),
            "deletions": range(10),
            "code_churn": range(10),
            "files_modified": range(10),
            "msg_len": range(10),
            "num_parents": [1] * 10,
            "is_merge": [False] * 10,
            "time_since_last_commit": range(10),
            "run_number": range(10)
        })

        (
            X_train,
            y_train,
            X_validation,
            y_validation,
            features
        ) = train.split_data(model_df)

        # Check that both datasets contain records
        self.assertGreater(len(X_train), 0)
        self.assertGreater(len(X_validation), 0)

        # Check that training records precede validation records
        self.assertLess(
            model_df.loc[X_train.index, "created_at"].max(),
            model_df.loc[X_validation.index, "created_at"].min()
        )

        # Check that the expected features are returned
        self.assertEqual(len(features), 12)
        self.assertEqual(list(X_train.columns), features)

        # Check that target values are binary
        self.assertTrue(set(y_train.unique()).issubset({0, 1}))
        self.assertTrue(set(y_validation.unique()).issubset({0, 1}))

    
    def test_train_model_fits_pipeline_and_selects_threshold(self):
        """Check that training produces a fitted model and valid threshold."""

        X_train = pd.DataFrame({
            "repo": ["repo/a", "repo/b", "repo/a", "repo/b",
                     "repo/a", "repo/b", "repo/a", "repo/b"],
            "event": ["push", "pull_request"] * 4,
            "head_branch": ["main", "dev"] * 4,
            "additions": [10, 20, 5, 15, 30, 8, 12, 25],
            "deletions": [2, 5, 1, 3, 8, 2, 4, 6],
            "code_churn": [12, 25, 6, 18, 38, 10, 16, 31],
            "files_modified": [1, 2, 1, 3, 4, 1, 2, 3],
            "msg_len": [20, 30, 15, 25, 40, 18, 22, 35],
            "num_parents": [1] * 8,
            "is_merge": [0, 1] * 4,
            "time_since_last_commit": [100, 200, 150, 300,
                                       250, 120, 180, 350],
            "run_number": list(range(1, 9))
        })

        y_train = pd.Series([0, 1, 0, 1, 0, 1, 0, 1])

        X_validation = X_train.iloc[:4].copy()
        y_validation = pd.Series([0, 1, 0, 1])

        model_pipeline, threshold, validation_f1 = train.train_model(
            X_train,
            y_train,
            X_validation,
            y_validation
        )

        # Check that the model is fitted and produces probabilities
        probabilities = model_pipeline.predict_proba(X_validation)

        self.assertEqual(probabilities.shape, (4, 2))
        self.assertTrue(np.all(np.isfinite(probabilities)))

        # Check threshold and F1 score
        self.assertGreaterEqual(threshold, 0)
        self.assertLessEqual(threshold, 1)
        self.assertGreaterEqual(validation_f1, 0)
        self.assertLessEqual(validation_f1, 1)


    def test_save_model_creates_loadable_artifact(self):
        """Check that a trained model can be saved and reloaded."""

        from unittest.mock import patch
        import joblib

        model_pipeline = train.Pipeline([
            ("classifier", train.DecisionTreeClassifier(random_state=42))
        ])

        model_pipeline.fit(
            pd.DataFrame({"feature": [1, 2, 3, 4]}),
            [0, 0, 1, 1]
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            temporary_model_path = Path(temp_dir) / "test_model.joblib"

            with patch.object(train, "MODEL_DIR", Path(temp_dir)):
                with patch.object(train, "MODEL_PATH", temporary_model_path):

                    train.save_model(model_pipeline, 0.5)

                    self.assertTrue(temporary_model_path.exists())

                    artifact = joblib.load(temporary_model_path)

                    self.assertIn("pipeline", artifact)
                    self.assertEqual(artifact["threshold"], 0.5)
                    self.assertEqual(artifact["model_name"], "Decision Tree")
                    self.assertEqual(artifact["model_version"], "1.0")

                    predictions = artifact["pipeline"].predict(
                        pd.DataFrame({"feature": [2, 3]})
                    )

                    self.assertEqual(len(predictions), 2)


if __name__ == "__main__":
    unittest.main()
