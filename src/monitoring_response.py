
from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
REPORT_PATH = PROJECT_DIR / "data" / "drift_monitoring_report.csv"


def main():
    print("Evaluating workflow monitoring results...")

    report = pd.read_csv(REPORT_PATH)

    flagged = report[report["drift_flag"] == True]

    if flagged.empty:
        print("No potential feature drift detected.")
        print("Continue routine monitoring.")
        return

    print("\nPotential drift detected in:")
    print(flagged[["feature", "ks_statistic", "psi"]].to_string(index=False))

    strong_drift = flagged[flagged["psi"] >= 0.20]

    print("\nRecommended operational response:")

    if not strong_drift.empty:
        print("- Investigate features with PSI >= 0.20.")
        print("- Check whether workflow behaviour has changed.")
    else:
        print("- Investigate flagged feature distributions.")

    print("- Obtain newly labelled workflow outcomes.")
    print("- Evaluate precision, recall, F1 and PR-AUC.")
    print("- Compare performance against the existing model.")
    print("- Retrain only if performance or operational requirements justify it.")
    print("- Validate any candidate model before deployment.")

    print("\nNo automatic retraining or deployment has been performed.")


if __name__ == "__main__":
    main()
