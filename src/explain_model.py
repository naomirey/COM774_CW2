
from pathlib import Path

import joblib
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "models" / "cicd_failure_model.joblib"
OUTPUT_PATH = PROJECT_DIR / "data" / "feature_importance.csv"


def main():
    print("Loading trained model...")

    artifact = joblib.load(MODEL_PATH)
    pipeline = artifact["pipeline"]

    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    feature_names = preprocessor.get_feature_names_out()
    importance = classifier.feature_importances_

    results = pd.DataFrame({
        "feature": feature_names,
        "importance": importance
    })

    results = results.sort_values(
        "importance", ascending=False
    ).reset_index(drop=True)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_PATH, index=False)

    print("\nModel:", artifact["model_name"])
    print("Version:", artifact["model_version"])
    print("\nTop 15 influential features:")
    print(results.head(15).to_string(index=False))
    print("\nReport saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
