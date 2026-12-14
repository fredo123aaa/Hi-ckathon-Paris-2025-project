# Hi!ckathon Paris 2025 Project

## 📋 Project Overview
This project was developed during the **Hi!ckathon Paris 2025**, a weekend hackathon focused on predicting student math scores using approximately 200 variables (both categorical and numerical). The original project reported Top 3 performance and R² = 0.79. These historical figures have not been independently reproduced; a leaderboard reference and the exact evaluation split are still needed.

## 🎯 Objective
Predict student **MathScore** based on educational, demographic, and contextual variables from international assessment data.

## 📊 Dataset
- **Training data**: `X_train.csv`, `y_train.csv` (MathScore labels)
- **Testing data**: `X_test.csv`
- **Features**: ~200 variables including:
  - Student demographic information
  - Educational context variables
  - Assessment conditions
  - Country/school identifiers

## 🔧 Methodology

### 1. Data Preprocessing
- Removed irrelevant columns (country IDs, administrative codes, etc.)
- Drop features with ≥90% missing values in the per-year training partition
- Handled categorical variables appropriately for tree-based models

### 2. Feature Selection Strategy
Implemented a **two-stage feature selection approach**:
1. **Quick CatBoost model** trained on a sample to identify top-50 most important features
2. **Ensured categorical features were retained** regardless of importance score

### 3. Model Architecture
- **CatBoost Regressor** with year-specific models (2015, 2018, 2022)
- **Hyperparameters**:
  - Loss function: RMSE
  - Iterations: 1500 (with early stopping)
  - Depth: 8
  - Learning rate: 0.05
  - Subsampling: 0.8

### 4. Training Strategy
- Separate models trained for each assessment year (2015, 2018, 2022)
- Train/validation split (80/20)
- Categorical feature handling native to CatBoost

## 🏆 Performance
- **Historical reported R²**: 0.79 (Top 3 claim; source/evaluation protocol pending)
- **RMSE**: Varied by year (88.29 for 2015, 81.57 for 2018, 50.43 for 2022)

## Run and input contract

Install `python -m pip install -r requirements.txt`, then run `notebook.ipynb` from this repository root. Obtain the three original files from the competition organizer using your authorized access and place them in `data/`: `X_train.csv`, `X_test.csv`, `y_train.csv`. Do not substitute the tracked cleaned feature file for the full feature/label/test set. The public repository does not currently provide a verified access URL or redistribution license; those are needed from the organizer/owner.

`HICKATHON_DATA_DIR` can override that directory. Feature files require unique `Unnamed: 0` IDs, matching feature columns and Year in 2015/2018/2022. Labels require exactly the training IDs and nonmissing MathScore. Labels are aligned by ID, not row position. The full dataset is the default. Set `DEBUG_ROWS` explicitly for a small trial; debug exports use a distinct filename. A debug sample must still contain enough rows in every year for the per-year models.

Missing-feature filtering and importance selection use training rows only; IDs are removed as predictors, and missing categorical values receive a consistent placeholder. Previous notebook outputs were cleared after these protocol changes. Run `python -m pytest -q` to check input errors, schema validation and ID alignment with synthetic files. Full-data CatBoost training and submission and leaderboard results remain unverified until organizer inputs are available.

The tested Python 3.12 CPU-check package versions are recorded in `requirements-checks.txt`. This is separate from the full notebook/training dependency environment.
