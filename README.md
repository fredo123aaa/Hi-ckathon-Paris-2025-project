# Hi!ckathon Paris 2025 Project

## 📋 Project Overview
This project was developed during the **Hi!ckathon Paris 2025**, a weekend hackathon focused on predicting student math scores using approximately 200 variables (both categorical and numerical). The solution achieved **Top 3 performance** with an **R² score of 0.79**.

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
- Dropped features with ≥90% missing values in test data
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
- **Best R² Score**: 0.79 (Top 3 in competition)
- **RMSE**: Varied by year (88.29 for 2015, 81.57 for 2018, 50.43 for 2022)
