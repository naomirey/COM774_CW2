
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "models" / "cicd_failure_model.joblib"
OUTPUT_PATH = PROJECT_DIR / "data" / "decision_tree_visualisation.png"


def main():
    print("Loading trained Decision Tree...")

    artifact = joblib.load(MODEL_PATH)
    pipeline = artifact["pipeline"]

    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    feature_names = preprocessor.get_feature_names_out()

    plt.figure(figsize=(24, 12))

    plot_tree(
        classifier,
        feature_names=feature_names,
        class_names=["Success", "Failure"],
        filled=True,
        rounded=True,
        max_depth=3,
        fontsize=8
    )

    plt.title(
        "CI/CD Workflow Failure Prediction - Decision Tree",
        fontsize=16
    )

    plt.tight_layout()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUTPUT_PATH, dpi=200, bbox_inches="tight")

    print("Visualisation saved to:", OUTPUT_PATH)

    plt.show()


if __name__ == "__main__":
    main()
