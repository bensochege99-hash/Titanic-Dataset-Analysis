"""
feature_engineering.py
-----------------------
Builds derived features from the cleaned Titanic training dataset:
  1. FamilySize, IsAlone
  2. Title (extracted from Name)
  3. AgeGroup (Child, Teen, Adult, Senior)
  4. FarePerPerson
  5. Categorical encoding (one-hot)
  6. Feature transformations (log-scale, standardisation)
  7. Optional interaction features
Outputs: data/train_engineered.csv
"""

import os
import re
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
# Age bin boundaries for AgeGroup feature
CHILD_AGE_MAX = 12    # 0–12 years: Child
TEEN_AGE_MAX = 17     # 13–17 years: Teen
ADULT_AGE_MAX = 60    # 18–60 years: Adult
                      # 60+ years:   Senior

AGE_BINS = [0, CHILD_AGE_MAX, TEEN_AGE_MAX, ADULT_AGE_MAX, np.inf]
AGE_LABELS = ["Child", "Teen", "Adult", "Senior"]

# Titles considered rare (grouped to avoid sparse one-hot columns)
RARE_TITLES = frozenset({
    "Dr", "Rev", "Col", "Major", "Capt", "Sir", "Lady",
    "Jonkheer", "Don", "Countess", "Dona"
})
# Title normalisation map
TITLE_MAP = {"Mme": "Mrs", "Ms": "Miss", "Mlle": "Miss"}


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")

CLEANED_PATH = os.path.join(DATA_DIR, "train_cleaned.csv")
ENGINEERED_PATH = os.path.join(DATA_DIR, "train_engineered.csv")


# ---------------------------------------------------------------------------
# 1. Derived features
# ---------------------------------------------------------------------------
def add_family_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add FamilySize and IsAlone."""
    df = df.copy()
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
    print("Added: FamilySize, IsAlone")
    return df


def extract_title(name: str) -> str:
    """Extract title from a passenger name string."""
    match = re.search(r",\s*([^.]+)\.", name)
    if match:
        title = match.group(1).strip()
    else:
        # Fallback: look for anything before the first dot
        match2 = re.search(r"([A-Za-z]+)\.", name)
        title = match2.group(1).strip() if match2 else "Other"

    if title in RARE_TITLES:
        return "Rare"
    return TITLE_MAP.get(title, title)


def add_title(df: pd.DataFrame) -> pd.DataFrame:
    """Extract and add Title column from Name."""
    df = df.copy()
    df["Title"] = df["Name"].apply(extract_title)
    print(f"Added: Title  (unique values: {sorted(df['Title'].unique())})")
    return df


def add_age_group(df: pd.DataFrame) -> pd.DataFrame:
    """Bin Age into ordinal categories."""
    df = df.copy()
    df["AgeGroup"] = pd.cut(df["Age"], bins=AGE_BINS, labels=AGE_LABELS)
    df["AgeGroup"] = df["AgeGroup"].astype(str)
    print(f"Added: AgeGroup  (bins: {AGE_LABELS})")
    return df


def add_fare_per_person(df: pd.DataFrame) -> pd.DataFrame:
    """Fare divided by family size."""
    df = df.copy()
    df["FarePerPerson"] = df["Fare"] / df["FamilySize"]
    print("Added: FarePerPerson")
    return df


# ---------------------------------------------------------------------------
# 2. Categorical encoding
# ---------------------------------------------------------------------------
def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """
    One-hot encode: Sex, Embarked, Title, Deck, AgeGroup
    Ordinal encode: Pclass is already numeric (1=first, 3=third)
    """
    df = df.copy()
    ohe_cols = ["Sex", "Embarked", "Title", "Deck", "AgeGroup"]
    # Only encode columns that exist
    ohe_cols = [c for c in ohe_cols if c in df.columns]
    df = pd.get_dummies(df, columns=ohe_cols, drop_first=False, dtype=int)
    print(f"One-hot encoded: {ohe_cols}")
    return df


# ---------------------------------------------------------------------------
# 3. Interaction features (optional)
# ---------------------------------------------------------------------------
def add_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Combine features for added signal."""
    df = df.copy()
    df["Pclass_x_Fare"] = df["Pclass"] * df["Fare"]
    print("Added interaction feature: Pclass_x_Fare")
    return df


# ---------------------------------------------------------------------------
# 4. Feature transformations
# ---------------------------------------------------------------------------
def log_transform(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    """Apply log1p transform to reduce skewness."""
    df = df.copy()
    for col in columns:
        if col in df.columns:
            df[f"log_{col}"] = np.log1p(df[col])
    print(f"Log-transformed: {[c for c in columns if c in df.columns]}")
    return df


def standardise(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    """Z-score standardisation using sklearn StandardScaler."""
    df = df.copy()
    scaler = StandardScaler()
    existing = [c for c in columns if c in df.columns]
    if existing:
        df[existing] = scaler.fit_transform(df[existing])
        print(f"Standardised (z-score): {existing}")
    return df


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def engineer_features(
    input_path: str = CLEANED_PATH,
    output_path: str = ENGINEERED_PATH,
    standardise_features: bool = True,
) -> pd.DataFrame:
    """Full feature engineering pipeline. Returns engineered DataFrame."""
    df = pd.read_csv(input_path)
    print(f"Loaded cleaned data: {df.shape[0]} rows × {df.shape[1]} columns\n")

    # Derived features
    df = add_family_features(df)
    df = add_title(df)
    df = add_age_group(df)
    df = add_fare_per_person(df)

    # Transformations (before encoding, while column names are simple)
    df = log_transform(df, ["Fare", "Age", "FarePerPerson"])

    # Interaction features
    df = add_interaction_features(df)

    # Encoding
    df = encode_categoricals(df)

    # Drop columns not useful for modelling
    drop_cols = ["PassengerId", "Name", "Ticket"]
    df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True)

    # Standardise numeric columns for distance-based models
    if standardise_features:
        numeric_cols = ["Age", "Fare", "FamilySize", "FarePerPerson",
                        "log_Fare", "log_Age", "log_FarePerPerson"]
        df = standardise(df, numeric_cols)

    df.to_csv(output_path, index=False)
    print(f"\nEngineered dataset saved to: {output_path}")
    print(f"Final shape: {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"Columns: {list(df.columns)}")

    return df


if __name__ == "__main__":
    engineer_features()
