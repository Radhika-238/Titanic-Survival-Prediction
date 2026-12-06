# Titanic Survival Prediction

## Project Overview

An end-to-end machine learning project developed for the Kaggle Titanic competition to predict passenger survival based on demographic information, ticket details, passenger class, and family relationships.

The project implements exploratory data analysis, feature engineering, automated preprocessing pipelines, model comparison, stratified cross-validation, and hyperparameter optimization to identify an effective classification model.

## Tech Stack

- **Programming Language:** Python
- **Data Analysis:** Pandas, NumPy
- **Data Visualization:** Matplotlib
- **Machine Learning:** Scikit-learn, XGBoost
- **Development Environment:** Kaggle Notebooks, Jupyter Notebook

## Dataset

The dataset is obtained from the Kaggle Titanic - Machine Learning from Disaster competition.

- Training dataset: 891 passenger records
- Testing dataset: 418 passenger records
- Target variable: `Survived`
  - 0 — Did not survive
  - 1 — Survived
- Problem type: Binary Classification
- Evaluation metric: Accuracy

**Dataset:** [Kaggle Titanic Competition](https://www.kaggle.com/competitions/titanic/data)

## Project Workflow

### 1. Exploratory Data Analysis

- Analysed data distributions, missing values, and duplicate records.
- Investigated relationships between passenger survival and gender, age, ticket class, fare, family size, and embarkation port.
- Identified outliers and examined numerical feature distributions.

### 2. Feature Engineering

- Created `family` by combining the number of siblings, spouses, parents, and children, including the passenger.
- Created `has_cabin` to capture information about cabin availability.
- Removed identifier columns and raw text features for baseline modelling.

### 3. Data Preprocessing

- Applied median imputation for numerical features.
- Applied mode imputation for categorical features.
- Implemented ordinal encoding and one-hot encoding.
- Standardized selected numerical features using StandardScaler.
- Integrated preprocessing operations using Scikit-learn Pipeline and ColumnTransformer to prevent preprocessing-related data leakage during cross-validation.

### 4. Model Development

Trained and evaluated six machine learning algorithms:

- Logistic Regression
- Decision Tree
- Random Forest
- K-Nearest Neighbors
- Support Vector Machine
- XGBoost

### 5. Model Evaluation

Implemented 5-fold Stratified Cross-Validation to evaluate model performance while maintaining class proportions across folds.

| Model | Mean CV Accuracy |
|---|---:|
| Logistic Regression | 79.13% |
| Decision Tree | 80.58% |
| Random Forest | 81.26% |
| K-Nearest Neighbors | 78.67% |
| Support Vector Machine | 82.38% |
| XGBoost | 81.93% |

### 6. Hyperparameter Optimization

Performed hyperparameter tuning using GridSearchCV on the three best-performing models.

| Model | Before Tuning | After Tuning |
|---|---:|---:|
| Support Vector Machine | 82.38% | 82.38% |
| Random Forest | 81.26% | 83.84% |
| XGBoost | 81.93% | **84.62%** |

XGBoost was selected as the final model based on its cross-validation performance.

## Final Results

| Metric | Result |
|---|---:|
| Best Performing Model | XGBoost |
| Best Cross-Validation Accuracy | 84.62% |
| Kaggle Public Leaderboard Score | 0.76794 |
| Kaggle Public Leaderboard Accuracy | 76.79% |

The difference between cross-validation and leaderboard performance highlights opportunities to improve model generalization through additional feature engineering and validation strategies.

## Repository Structure

```text
Titanic-Survival-Prediction/
├── titanic-dataset.ipynb
└── README.md
```

## Getting Started

### Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/Titanic-Survival-Prediction.git
cd Titanic-Survival-Prediction
```

### Install Dependencies

```bash
pip install numpy pandas matplotlib scikit-learn xgboost jupyter
```

### Run the Notebook

1. Download the training and testing datasets from the Kaggle Titanic competition.
2. Update the dataset paths in the notebook according to your local environment.
3. Open the notebook using Jupyter Notebook or Kaggle.
4. Execute the cells sequentially to reproduce the workflow and generate predictions.

## Future Improvements

- Extract passenger titles from names.
- Explore advanced age imputation techniques.
- Engineer family categories and ticket group features.
- Investigate feature importance using SHAP.
- Experiment with LightGBM and CatBoost.
- Implement model blending and stacking.
- Improve model generalization through advanced validation techniques.

## Key Learnings

This project demonstrates the practical implementation of an end-to-end machine learning workflow, including data preprocessing, feature engineering, model selection, cross-validation, hyperparameter optimization, and competition submission.

## Author

**Radhika Agarwal**
