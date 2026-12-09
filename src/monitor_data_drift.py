
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_DIR / "data" / "github_CICD_pipeline_failures.csv"
REPORT_PATH = PROJECT_DIR / "data" / "drift_monitoring_report.csv"

# Initial investigation thresholds.
KS_THRESHOLD = 0.10
PSI_THRESHOLD = 0.20



def calculate_psi(reference, current):
    """Calculate PSI using categories for discrete features
    and reference quantile bins for continuous features."""

    reference = pd.Series(reference).dropna()
    current = pd.Series(current).dropna()

    if reference.empty or current.empty:
        return np.nan

    # Convert values to numeric where possible.
    reference = pd.to_numeric(reference, errors="coerce").dropna()
    current = pd.to_numeric(current, errors="coerce").dropna()

    if reference.empty or current.empty:
        return np.nan

    # Use categorical PSI for binary and low-cardinality features.
    if reference.nunique() <= 10:
        categories = sorted(set(reference.unique()) | set(current.unique()))

        reference_counts = reference.value_counts().reindex(
            categories, fill_value=0
        )
        current_counts = current.value_counts().reindex(
            categories, fill_value=0
        )

    else:
        # Use reference-data quantiles for continuous features.
        bins = np.unique(
            np.quantile(reference, np.linspace(0, 1, 11))
        )

        if len(bins) < 2:
            return 0.0

        bins[0] = -np.inf
        bins[-1] = np.inf

        reference_counts = np.histogram(reference, bins=bins)[0]
        current_counts = np.histogram(current, bins=bins)[0]

    # Convert counts to proportions.
    reference_pct = np.asarray(reference_counts, dtype=float) / len(reference)
    current_pct = np.asarray(current_counts, dtype=float) / len(current)

    # Smooth zero proportions to avoid division by zero.
    epsilon = 0.0001
    reference_pct = np.clip(reference_pct, epsilon, None)
    current_pct = np.clip(current_pct, epsilon, None)

    return float(
        np.sum(
            (current_pct - reference_pct)
            * np.log(current_pct / reference_pct)
        )
    )


def main():
    print("Starting workflow data drift monitoring...")

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    data = pd.read_csv(DATA_PATH)

    # Reconstruct the labelled modelling population.
    labels = {
        "success": 0,
        "passed": 0,
        "failure": 1,
        "failed": 1,
        "errored": 1,
        "startup_failure": 1,
    }

    data["target"] = (
        data["conclusion"]
        .astype("string")
        .str.lower()
        .map(labels)
    )

    data = data[data["target"].notna()].copy()

    required = [
        "event",
        "num_parents",
        "is_merge",
        "time_since_last_commit",
        "run_attempt",
    ]

    data = data.dropna(subset=required).copy()

    data["created_at"] = pd.to_datetime(
        data["created_at"], utc=True, errors="coerce"
    )

    data = data.dropna(subset=["created_at"])
    data = data[data["created_at"].dt.year.isin([2025, 2026])]
    data = data[
        ~(
            (data["created_at"].dt.year == 2025)
            & (data["created_at"].dt.month == 2)
        )
    ]

    data["code_churn"] = (
        pd.to_numeric(data["additions"], errors="coerce")
        + pd.to_numeric(data["deletions"], errors="coerce")
        )

    data = data.sort_values("created_at")

    # Match the chronological split used in model development.
    split_position = int(len(data) * 0.60)

    reference = data.iloc[:split_position].copy()
    current = data.iloc[int(len(data) * 0.80):].copy()

    print(f"Reference records: {len(reference)}")
    print(f"Current comparison records: {len(current)}")

    numerical_features = [
        "additions",
        "deletions",
        "code_churn",
        "files_modified",
        "msg_len",
        "num_parents",
        "is_merge",
        "time_since_last_commit",
        "run_number",
    ]

    results = []

    for feature in numerical_features:
        reference_values = pd.to_numeric(
            reference[feature], errors="coerce"
        ).dropna()

        current_values = pd.to_numeric(
            current[feature], errors="coerce"
        ).dropna()

        ks_statistic, p_value = ks_2samp(
            reference_values, current_values
        )

        psi = calculate_psi(reference_values, current_values)

        flagged = (
            ks_statistic >= KS_THRESHOLD
            or psi >= PSI_THRESHOLD
        )

        results.append({
            "feature": feature,
            "ks_statistic": ks_statistic,
            "p_value": p_value,
            "psi": psi,
            "drift_flag": flagged,
        })

    report = pd.DataFrame(results)
    report.to_csv(REPORT_PATH, index=False)

    print("\nDrift monitoring results:")
    print(report.to_string(index=False))

    print(f"\nReport saved to: {REPORT_PATH}")

    flagged_features = report.loc[
        report["drift_flag"], "feature"
    ].tolist()

    if flagged_features:
        print("\nWARNING: Potential feature drift detected:")
        print(", ".join(flagged_features))
        print("Investigate before deciding whether retraining is needed.")
    else:
        print("\nNo features exceeded the configured thresholds.")


if __name__ == "__main__":
    main()
