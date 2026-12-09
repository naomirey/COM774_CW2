
from train import load_and_prepare_data, split_data

import pandas as pd
import numpy as np
from scipy.stats import ks_2samp


# Reconstruct the same chronological split
model_df = load_and_prepare_data()

(
    X_train,
    y_train,
    X_validation,
    y_validation,
    X_test,
    y_test,
    features,
) = split_data(model_df)


# Features to compare
numeric_features = [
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

categorical_features = [
    "repo",
    "event",
    "head_branch",
]


# Compare numerical distributions using the Kolmogorov-Smirnov test
numeric_results = []

for feature in numeric_features:
    train_values = pd.to_numeric(
        X_train[feature], errors="coerce"
    ).dropna()

    test_values = pd.to_numeric(
        X_test[feature], errors="coerce"
    ).dropna()

    statistic, p_value = ks_2samp(train_values, test_values)

    numeric_results.append({
        "feature": feature,
        "train_median": train_values.median(),
        "test_median": test_values.median(),
        "ks_statistic": statistic,
        "p_value": p_value,
    })


print("\nNumerical feature comparison:")
print(
    pd.DataFrame(numeric_results).to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# Compare categorical distributions using Population Stability Index (PSI)

def calculate_psi(train_values, test_values, top_n=20):
    train_values = train_values.astype(str)
    test_values = test_values.astype(str)

    # Keep the most common training categories.
    # Group less frequent and previously unseen categories as Other.
    top_categories = set(
        train_values.value_counts().head(top_n).index
    )

    train_grouped = train_values.where(
        train_values.isin(top_categories), "Other"
    )

    test_grouped = test_values.where(
        test_values.isin(top_categories), "Other"
    )

    train_share = train_grouped.value_counts(normalize=True)
    test_share = test_grouped.value_counts(normalize=True)

    categories = train_share.index.union(test_share.index)

    train_share = train_share.reindex(categories, fill_value=0)
    test_share = test_share.reindex(categories, fill_value=0)

    epsilon = 0.000001

    train_share = train_share.clip(lower=epsilon)
    test_share = test_share.clip(lower=epsilon)

    return (
        (test_share - train_share)
        * np.log(test_share / train_share)
    ).sum()


categorical_results = []

for feature in categorical_features:
    train_values = X_train[feature].fillna("Missing")
    test_values = X_test[feature].fillna("Missing")

    psi = calculate_psi(train_values, test_values)

    categorical_results.append({
        "feature": feature,
        "train_categories": train_values.nunique(),
        "test_categories": test_values.nunique(),
        "psi_top20": psi,
    })


print("\nCategorical feature comparison (top 20 categories):")
print(
    pd.DataFrame(categorical_results).to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nTop 10 repositories: training vs test distribution")

train_repo_share = (
    X_train["repo"]
    .fillna("Missing")
    .value_counts(normalize=True)
)

test_repo_share = (
    X_test["repo"]
    .fillna("Missing")
    .value_counts(normalize=True)
)

top_repositories = train_repo_share.head(10).index

repo_comparison = pd.DataFrame({
    "training_share": train_repo_share.reindex(
        top_repositories, fill_value=0
    ),
    "test_share": test_repo_share.reindex(
        top_repositories, fill_value=0
    ),
})

repo_comparison["change_percentage_points"] = (
    repo_comparison["test_share"]
    - repo_comparison["training_share"]
) * 100

print(
    repo_comparison.to_string(
        float_format=lambda x: f"{x:.2f}%"
    )
)

# Measure how much test data comes from repositories
# that were not present in the training set.
unseen_repositories = (
    ~X_test["repo"].isin(X_train["repo"].dropna().unique())
)

print(
    "\nTest records from previously unseen repositories:",
    int(unseen_repositories.sum())
)

print(
    "Percentage of test records from unseen repositories:",
    f"{unseen_repositories.mean() * 100:.2f}%"
)
