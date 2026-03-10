"""
data_cleaning.py
----------------
Performs data cleaning on the Titanic training dataset:
  1. Missing value handling
  2. Outlier detection and capping
  3. Data consistency checks and deduplication
Outputs: data/train_cleaned.csv
"""

import os
import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
# Fare uses a more lenient multiplier (3.0) because ticket prices are highly
# right-skewed and genuinely extreme values exist (e.g., group bookings).
FARE_IQR_MULTIPLIER = 3.0
# Standard 1.5×IQR cap for age — removes biologically implausible extremes.
AGE_IQR_MULTIPLIER = 1.5


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")

TRAIN_PATH = os.path.join(DATA_DIR, "train.csv")
CLEANED_PATH = os.path.join(DATA_DIR, "train_cleaned.csv")


# ---------------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------------
def load_data(path: str) -> pd.DataFrame:
    """Load raw CSV data."""
    df = pd.read_csv(path)
    print(f"Loaded data: {df.shape[0]} rows × {df.shape[1]} columns")
    return df


# ---------------------------------------------------------------------------
# 2. Missing value handling
# ---------------------------------------------------------------------------
def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Strategy per column:
      - Age      : impute with median; add binary flag 'Age_missing'
      - Cabin    : too many missing values (~77%) → drop column;
                   extract deck indicator before dropping
      - Embarked : impute with mode (only 2 missing)
    """
    df = df.copy()

    print("\n--- Missing values before cleaning ---")
    print(df.isnull().sum()[df.isnull().sum() > 0])

    # Age: flag + median imputation
    df["Age_missing"] = df["Age"].isnull().astype(int)
    age_median = df["Age"].median()
    df["Age"] = df["Age"].fillna(age_median)
    print(f"\nAge: imputed {df['Age_missing'].sum()} missing values with median={age_median:.1f}")

    # Cabin: extract deck letter (first character) before dropping
    df["Deck"] = df["Cabin"].apply(
        lambda x: x[0] if pd.notna(x) and str(x).strip() != "" else "Unknown"
    )
    df.drop(columns=["Cabin"], inplace=True)
    print("Cabin: extracted Deck, then dropped Cabin column")

    # Embarked: mode imputation
    if df["Embarked"].isnull().any():
        mode_emb = df["Embarked"].mode()[0]
        df["Embarked"] = df["Embarked"].fillna(mode_emb)
        print(f"Embarked: imputed missing values with mode='{mode_emb}'")

    print("\n--- Missing values after cleaning ---")
    print(df.isnull().sum()[df.isnull().sum() > 0])
    if df.isnull().sum().sum() == 0:
        print("No missing values remain.")

    return df


# ---------------------------------------------------------------------------
# 3. Outlier handling
# ---------------------------------------------------------------------------
def handle_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cap outliers using the IQR method:
      - Fare : cap at Q3 + 3×IQR  (right-skewed, very high values exist)
      - Age  : cap at Q3 + 1.5×IQR
    """
    df = df.copy()

    def iqr_cap(series: pd.Series, multiplier: float = 1.5) -> pd.Series:
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        upper = q3 + multiplier * iqr
        lower = q1 - multiplier * iqr
        capped = series.clip(lower=lower, upper=upper)
        n_capped = ((series < lower) | (series > upper)).sum()
        return capped, lower, upper, n_capped

    fare_capped, fare_lo, fare_hi, n_fare = iqr_cap(df["Fare"], multiplier=FARE_IQR_MULTIPLIER)
    df["Fare"] = fare_capped
    print(f"\nFare outliers capped: {n_fare} values clipped to [{fare_lo:.2f}, {fare_hi:.2f}]")

    age_capped, age_lo, age_hi, n_age = iqr_cap(df["Age"], multiplier=AGE_IQR_MULTIPLIER)
    df["Age"] = age_capped
    print(f"Age outliers capped: {n_age} values clipped to [{age_lo:.2f}, {age_hi:.2f}]")

    return df


# ---------------------------------------------------------------------------
# 4. Data consistency
# ---------------------------------------------------------------------------
def fix_consistency(df: pd.DataFrame) -> pd.DataFrame:
    """
    - Standardise Sex to lowercase 'male'/'female'
    - Standardise Embarked to uppercase single letter
    - Remove duplicate rows
    """
    df = df.copy()

    # Standardise Sex
    df["Sex"] = df["Sex"].str.strip().str.lower()
    assert df["Sex"].isin(["male", "female"]).all(), "Unexpected Sex values detected"

    # Standardise Embarked
    df["Embarked"] = df["Embarked"].str.strip().str.upper()

    # Remove duplicates
    n_before = len(df)
    df.drop_duplicates(inplace=True)
    n_removed = n_before - len(df)
    print(f"\nDuplicates removed: {n_removed}")

    return df


# ---------------------------------------------------------------------------
# 5. Save cleaned data
# ---------------------------------------------------------------------------
def save_data(df: pd.DataFrame, path: str) -> None:
    df.to_csv(path, index=False)
    print(f"\nCleaned dataset saved to: {path}")
    print(f"Final shape: {df.shape[0]} rows × {df.shape[1]} columns")


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def clean_data(input_path: str = TRAIN_PATH, output_path: str = CLEANED_PATH) -> pd.DataFrame:
    """Full cleaning pipeline. Returns cleaned DataFrame."""
    df = load_data(input_path)
    df = handle_missing_values(df)
    df = handle_outliers(df)
    df = fix_consistency(df)
    save_data(df, output_path)
    return df


if __name__ == "__main__":
    clean_data()
