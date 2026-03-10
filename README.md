# Titanic Dataset Analysis

AI Assignment 2 — Predictive modelling for Titanic survival through data cleaning, feature engineering, and feature selection.

---

## Project Structure

```
titanic_assignment/
│
├── data/
│   ├── train.csv                  # Raw training data (with Survived target)
│   ├── test.csv                   # Raw test data (no Survived column)
│   ├── train_cleaned.csv          # Output of data_cleaning.py
│   ├── train_engineered.csv       # Output of feature_engineering.py
│   └── train_selected.csv         # Output of feature_selection.py
│
├── notebooks/
│   ├── Titanic_Feature_Engineering.ipynb   # Full exploratory notebook
│   └── plots/                     # Auto-generated visualisations
│
├── scripts/
│   ├── data_cleaning.py           # Part 1: clean the raw dataset
│   ├── feature_engineering.py     # Part 2: derive and transform features
│   └── feature_selection.py       # Part 3: select the best features
│
├── README.md
└── requirements.txt
```

---

## How to Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run scripts in order

```bash
python scripts/data_cleaning.py        # → data/train_cleaned.csv
python scripts/feature_engineering.py  # → data/train_engineered.csv
python scripts/feature_selection.py    # → data/train_selected.csv
```

### 3. Open the notebook

```bash
jupyter lab notebooks/Titanic_Feature_Engineering.ipynb
# or
jupyter notebook notebooks/Titanic_Feature_Engineering.ipynb
```

---

## Approach

### Part 1 — Data Cleaning

| Column | Missing % | Strategy |
|--------|-----------|----------|
| Age | ~20% | Median imputation + binary `Age_missing` flag |
| Cabin | ~77% | Extract deck letter → `Deck`, then drop `Cabin` |
| Embarked | <1% | Mode imputation |

- **Outliers**: Fare capped at Q3 + 3×IQR; Age capped at Q3 + 1.5×IQR using the IQR method.
- **Consistency**: `Sex` normalised to lowercase; `Embarked` to uppercase; duplicates removed.

### Part 2 — Feature Engineering

| Feature | Description |
|---------|-------------|
| `FamilySize` | `SibSp + Parch + 1` |
| `IsAlone` | `1` if `FamilySize == 1`, else `0` |
| `Title` | Extracted from `Name` (Mr / Mrs / Miss / Master / Rare) |
| `AgeGroup` | Age bins: Child (0–12) / Teen (13–17) / Adult (18–60) / Senior (60+) |
| `FarePerPerson` | `Fare / FamilySize` |
| `log_Fare`, `log_Age`, `log_FarePerPerson` | Log1p transforms to reduce right skew |
| `Pclass_x_Fare` | Interaction: class × fare |
| One-hot encodings | `Sex`, `Embarked`, `Title`, `Deck`, `AgeGroup` |

### Part 3 — Feature Selection

1. **Correlation pruning** — features with `|r| > 0.90` with another feature are dropped (prevents multicollinearity).
2. **Random Forest importance** — features ranked by mean decrease in impurity using a 200-tree RF.
3. **Recursive Feature Elimination (RFE)** — final 15 features selected using RF + step-1 RFE.

---

## Key Findings

1. **Sex is the strongest predictor** — female survival ~74% vs male ~18%.
2. **Passenger class** strongly predicts survival — first-class advantage is clear.
3. **Fare and FarePerPerson** are highly informative as proxies for wealth/class.
4. **Family size** matters — solo travellers and very large families had lower survival rates.
5. **Title** captures hidden demographic signal beyond raw sex/age.
6. **Children** were prioritised in rescue operations.

---

## Requirements

See `requirements.txt`. Main dependencies:

- `pandas` — data manipulation
- `numpy` — numerical operations
- `scikit-learn` — Random Forest, RFE, StandardScaler
- `matplotlib` / `seaborn` — visualisations
- `jupyter` — notebook environment