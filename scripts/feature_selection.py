"""
feature_selection.py
--------------------
Performs feature selection on the engineered Titanic dataset:
  1. Correlation analysis — removes highly correlated / redundant features
  2. Feature importance via Random Forest
  3. (Optional) Recursive Feature Elimination (RFE)
Outputs a final list of selected features and prints a ranked report.
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for script use
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.preprocessing import LabelEncoder

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
RF_N_ESTIMATORS = 200  # used for both importance ranking and RFE


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")

ENGINEERED_PATH = os.path.join(DATA_DIR, "train_engineered.csv")
SELECTED_PATH = os.path.join(DATA_DIR, "train_selected.csv")
PLOTS_DIR = os.path.join(BASE_DIR, "notebooks", "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Correlation analysis
# ---------------------------------------------------------------------------
def remove_correlated_features(df: pd.DataFrame, threshold: float = 0.90) -> tuple:
    """
    Drop one of each pair of features with |correlation| > threshold.
    Returns (filtered_df, dropped_columns).
    """
    df = df.copy()
    feature_cols = [c for c in df.columns if c != "Survived"]
    corr_matrix = df[feature_cols].corr().abs()

    # Upper triangle mask
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [col for col in upper.columns if any(upper[col] > threshold)]

    if to_drop:
        print(f"\nDropping {len(to_drop)} highly correlated features (threshold={threshold}): {to_drop}")
        df.drop(columns=to_drop, inplace=True)
    else:
        print(f"\nNo features exceeded the correlation threshold of {threshold}.")

    return df, to_drop


# ---------------------------------------------------------------------------
# 2. Random Forest feature importance
# ---------------------------------------------------------------------------
def random_forest_importance(df: pd.DataFrame, n_top: int = 20) -> pd.Series:
    """
    Train a Random Forest and return feature importances sorted descending.
    Also saves a bar-chart plot.
    """
    X = df.drop(columns=["Survived"])
    y = df["Survived"]

    rf = RandomForestClassifier(n_estimators=RF_N_ESTIMATORS, random_state=RANDOM_STATE, n_jobs=-1)
    rf.fit(X, y)

    importances = pd.Series(rf.feature_importances_, index=X.columns)
    importances.sort_values(ascending=False, inplace=True)

    print(f"\n--- Top {n_top} feature importances (Random Forest) ---")
    print(importances.head(n_top).to_string())

    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    importances.head(n_top).plot(kind="bar", ax=ax)
    ax.set_title("Random Forest Feature Importances (Top 20)")
    ax.set_ylabel("Importance")
    ax.set_xlabel("Feature")
    plt.tight_layout()
    plot_path = os.path.join(PLOTS_DIR, "feature_importances.png")
    fig.savefig(plot_path)
    plt.close(fig)
    print(f"Importance plot saved to: {plot_path}")

    return importances


# ---------------------------------------------------------------------------
# 3. Recursive Feature Elimination (RFE) — optional
# ---------------------------------------------------------------------------
def rfe_selection(df: pd.DataFrame, n_features: int = 15) -> list:
    """
    Use RFE with a RandomForest estimator to select the top n features.
    Returns list of selected feature names.
    """
    X = df.drop(columns=["Survived"])
    y = df["Survived"]

    rf = RandomForestClassifier(n_estimators=RF_N_ESTIMATORS, random_state=RANDOM_STATE, n_jobs=-1)
    rfe = RFE(estimator=rf, n_features_to_select=n_features, step=1)
    rfe.fit(X, y)

    selected = list(X.columns[rfe.support_])
    ranking = pd.Series(rfe.ranking_, index=X.columns).sort_values()

    print(f"\n--- RFE selected {n_features} features ---")
    print(selected)
    print("\nRFE feature ranking (1 = selected):")
    print(ranking.to_string())

    return selected


# ---------------------------------------------------------------------------
# 4. Combine and save
# ---------------------------------------------------------------------------
def select_features(
    input_path: str = ENGINEERED_PATH,
    output_path: str = SELECTED_PATH,
    corr_threshold: float = 0.90,
    use_rfe: bool = True,
    n_rfe_features: int = 15,
) -> pd.DataFrame:
    """Full feature selection pipeline. Returns final DataFrame."""

    df = pd.read_csv(input_path)
    print(f"Loaded engineered data: {df.shape[0]} rows × {df.shape[1]} columns")

    # Step 1: remove highly correlated features
    df, dropped = remove_correlated_features(df, threshold=corr_threshold)

    # Step 2: Random Forest importance (informational, no filtering)
    importances = random_forest_importance(df)

    # Step 3: (Optional) RFE
    if use_rfe:
        rfe_features = rfe_selection(df, n_features=n_rfe_features)
        # Keep RFE-selected features plus Survived
        keep = rfe_features + ["Survived"]
        df_final = df[[c for c in keep if c in df.columns]]
    else:
        # Keep top-20 by RF importance plus Survived
        top_features = list(importances.head(20).index) + ["Survived"]
        df_final = df[[c for c in top_features if c in df.columns]]

    df_final.to_csv(output_path, index=False)
    print(f"\nSelected dataset saved to: {output_path}")
    print(f"Final shape: {df_final.shape[0]} rows × {df_final.shape[1]} columns")
    print(f"Selected features: {[c for c in df_final.columns if c != 'Survived']}")

    return df_final


if __name__ == "__main__":
    select_features()
