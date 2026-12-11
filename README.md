# Predictive Modeling Using Machine Learning

Supervised learning project covering both **classification** and **regression**, with model training, tuning, testing and visual evaluation.

## Objective

Build models that predict outcomes from data, compare algorithms, and evaluate them with proper metrics and plots.

| Part | Task | Dataset | Algorithms |
|------|------|---------|------------|
| A | Classification: malignant vs. benign tumor | Breast Cancer Wisconsin (569 samples, 30 features) | Logistic Regression (baseline), Decision Tree, Random Forest |
| B | Regression: disease progression score | Diabetes (442 samples, 10 features) | Linear Regression, Decision Tree, Random Forest |

Both datasets ship with scikit-learn, so no download is needed.

## Method

1. **Exploratory analysis**: class balance, correlation heatmap, feature distributions by class.
2. **Train/test split**: 80/20. Stratified for classification so class ratios are preserved.
3. **Hyperparameter tuning**: `GridSearchCV` with 5-fold cross-validation, optimising ROC AUC (classification) and R² (regression).
4. **Evaluation on the held-out test set**:
   - Classification: accuracy, precision, recall, F1, ROC AUC, average precision, confusion matrices, ROC and precision-recall curves.
   - Regression: R², RMSE, MAE, actual-vs-predicted and residual plots.
5. **Diagnostics**: decision tree depth study (overfitting), learning curve, feature importance.

## Results

### Classification (test set, 114 samples)

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|-------|---------:|----------:|-------:|---:|--------:|
| Logistic Regression | 0.9825 | 0.9861 | 0.9861 | 0.9861 | 0.9954 |
| Random Forest | 0.9561 | 0.9589 | 0.9722 | 0.9655 | 0.9931 |
| Decision Tree | 0.9035 | 0.9420 | 0.9028 | 0.9220 | 0.9358 |

![Confusion matrices](outputs/05_confusion_matrices.png)
![ROC and PR curves](outputs/06_roc_and_pr_curves.png)

### Regression (test set, 89 samples)

| Model | R² | RMSE | MAE |
|-------|---:|-----:|----:|
| Random Forest | 0.4832 | 52.33 | 42.22 |
| Linear Regression | 0.4526 | 53.85 | 42.79 |
| Decision Tree | 0.2949 | 61.12 | 49.37 |

![Regression diagnostics](outputs/11_regression_diagnostics.png)

## Observations

- On the breast cancer data, the simple linear model (Logistic Regression) beats the tree-based models. The classes are close to linearly separable, so extra model complexity adds little.
- A single Decision Tree overfits as depth grows (see `outputs/04_tree_depth_study.png`). Random Forest reduces that variance by averaging many trees.
- The test set is small (114 rows), so one or two predictions move accuracy by 1-2 points. Cross-validated scores are reported alongside for a steadier comparison.
- Regression R² is modest (about 0.45-0.48). The diabetes dataset has few features and substantial noise, and Linear Regression nearly matches Random Forest, which suggests the signal is mostly linear.

## Project structure

```
.
├── predictive_model.py     # full pipeline (Part A + Part B)
├── requirements.txt
├── README.md
└── outputs/
    ├── 01_class_balance.png ... 12_linear_coefficients.png
    ├── classification_results.csv
    ├── regression_results.csv
    └── dataset_summary.csv
```

## How to run

```bash
pip install -r requirements.txt
python predictive_model.py
```

All figures and tables are written to `outputs/` (the tuning step takes about a minute). A trained Random Forest is also saved there as `random_forest_classifier.joblib` (ignored by git).

## Tools

Python, scikit-learn, pandas, NumPy, Matplotlib, Seaborn.
