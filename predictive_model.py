"""
Task 2: Predictive Modeling Using Machine Learning  (full version)

PART A  Classification : predict malignant / benign tumor (Breast Cancer dataset)
        Models  : Logistic Regression (baseline), Decision Tree, Random Forest
        Steps   : EDA -> split -> train -> cross-validate -> tune -> evaluate
        Visuals : class balance, correlation heatmap, feature distributions,
                  confusion matrices, ROC, Precision-Recall, depth study,
                  learning curve, feature importance, decision tree diagram

PART B  Regression     : predict disease progression (Diabetes dataset)
        Models  : Linear Regression, Decision Tree, Random Forest
        Metrics : R2, RMSE, MAE;  actual-vs-predicted and residual plots

Run:  python predictive_model_full.py      (outputs go to ./outputs)
"""
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.model_selection import (train_test_split, cross_val_score,
                                     StratifiedKFold, KFold, GridSearchCV,
                                     learning_curve)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, plot_tree
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_curve, auc, precision_recall_curve,
                             average_precision_score, classification_report,
                             ConfusionMatrixDisplay, r2_score,
                             mean_squared_error, mean_absolute_error)

warnings.filterwarnings("ignore")
SEED = 42
OUT = "outputs"
os.makedirs(OUT, exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=150)
    plt.close(fig)
    print(f"  saved {name}")


# =====================================================================
# PART A : CLASSIFICATION
# =====================================================================
print("=" * 70)
print("PART A : CLASSIFICATION  (Breast Cancer)")
print("=" * 70)

# ---------- 1. Load + inspect ----------
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name="target")      # 0 = malignant, 1 = benign
names = list(data.target_names)                # ['malignant', 'benign']

print(f"Shape            : {X.shape}")
print(f"Missing values   : {int(X.isnull().sum().sum())}")
print(f"Duplicated rows  : {int(X.duplicated().sum())}")
print(f"Class counts     : malignant={int((y == 0).sum())}, benign={int((y == 1).sum())}")
X.describe().T.round(3).to_csv(f"{OUT}/dataset_summary.csv")

# ---------- 2. EDA ----------
print("\n[EDA]")
fig, ax = plt.subplots(figsize=(5, 4))
sns.countplot(x=y.map(dict(enumerate(names))), ax=ax,
              palette=["#d9534f", "#5cb85c"], order=names)
ax.set_title("Class balance")
ax.set_xlabel("")
for p in ax.patches:
    ax.annotate(int(p.get_height()), (p.get_x() + p.get_width() / 2, p.get_height()),
                ha="center", va="bottom")
save(fig, "01_class_balance.png")

# correlation heatmap on the 10 "mean" features (full 30x30 is unreadable)
mean_cols = [c for c in X.columns if c.startswith("mean")]
fig, ax = plt.subplots(figsize=(9, 7))
sns.heatmap(X[mean_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm",
            center=0, annot_kws={"size": 7}, ax=ax)
ax.set_title("Correlation between mean features")
save(fig, "02_correlation_heatmap.png")

# feature distributions split by class
top_corr = X.corrwith(y).abs().nlargest(6).index
fig, axes = plt.subplots(2, 3, figsize=(13, 7))
for col, ax in zip(top_corr, axes.ravel()):
    for cls, color in zip([0, 1], ["#d9534f", "#5cb85c"]):
        sns.kdeplot(X.loc[y == cls, col], ax=ax, fill=True, alpha=.4,
                    color=color, label=names[cls])
    ax.set_title(col)
    ax.legend(fontsize=8)
fig.suptitle("Six most class-separating features", fontsize=14)
save(fig, "03_feature_distributions.png")

# ---------- 3. Split ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y)
print(f"\nTrain size {len(X_train)} | Test size {len(X_test)} "
      f"(stratified: class ratio preserved)")

# ---------- 4. Depth study: why unconstrained trees overfit ----------
print("\n[Decision tree depth study]")
depths = range(1, 16)
tr_acc, te_acc = [], []
for d in depths:
    t = DecisionTreeClassifier(max_depth=d, random_state=SEED).fit(X_train, y_train)
    tr_acc.append(t.score(X_train, y_train))
    te_acc.append(t.score(X_test, y_test))
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(depths, tr_acc, "o-", label="Train accuracy")
ax.plot(depths, te_acc, "s-", label="Test accuracy")
ax.set_xlabel("max_depth")
ax.set_ylabel("Accuracy")
ax.set_title("Decision tree: depth vs. accuracy (overfitting)")
ax.legend()
save(fig, "04_tree_depth_study.png")

# ---------- 5. Hyperparameter tuning ----------
print("\n[Hyperparameter tuning with 5-fold stratified CV]")
cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

gs_lr = GridSearchCV(
    make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    {"logisticregression__C": [0.01, 0.1, 1, 10, 100]},
    cv=cv5, scoring="roc_auc", n_jobs=-1).fit(X_train, y_train)

gs_dt = GridSearchCV(
    DecisionTreeClassifier(random_state=SEED),
    {"max_depth": [2, 3, 4, 5, 6, 8], "min_samples_split": [2, 5, 10],
     "min_samples_leaf": [1, 2, 4]},
    cv=cv5, scoring="roc_auc", n_jobs=-1).fit(X_train, y_train)

gs_rf = GridSearchCV(
    RandomForestClassifier(random_state=SEED),
    {"n_estimators": [100, 300], "max_depth": [None, 6, 10],
     "min_samples_leaf": [1, 2, 4], "max_features": ["sqrt", "log2"]},
    cv=cv5, scoring="roc_auc", n_jobs=-1).fit(X_train, y_train)

for label, gs in [("Logistic Regression", gs_lr), ("Decision Tree", gs_dt),
                  ("Random Forest", gs_rf)]:
    print(f"  {label:20s} best CV AUC {gs.best_score_:.4f}  params {gs.best_params_}")

models = {
    "Logistic Regression": gs_lr.best_estimator_,
    "Decision Tree": gs_dt.best_estimator_,
    "Random Forest": gs_rf.best_estimator_,
}

# ---------- 6. Evaluate on the held-out test set ----------
print("\n[Test-set evaluation]")
rows, preds, probas = [], {}, {}
for name, model in models.items():
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    preds[name], probas[name] = pred, proba
    fpr, tpr, _ = roc_curve(y_test, proba)
    cv_scores = cross_val_score(model, X, y, cv=cv5, scoring="accuracy")
    rows.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred),
        "Recall": recall_score(y_test, pred),
        "F1": f1_score(y_test, pred),
        "ROC AUC": auc(fpr, tpr),
        "Avg Precision": average_precision_score(y_test, proba),
        "CV Acc (mean)": cv_scores.mean(),
        "CV Acc (std)": cv_scores.std(),
    })
    print(f"\n--- {name} ---")
    print(classification_report(y_test, pred, target_names=names))

results = pd.DataFrame(rows).set_index("Model").round(4)
results.to_csv(f"{OUT}/classification_results.csv")
print("\n=== Classification comparison ===")
print(results.to_string())

# ---------- 7. Visuals ----------
print("\n[Classification plots]")

# confusion matrices: raw counts (top) and row-normalised (bottom)
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
for j, (name, pred) in enumerate(preds.items()):
    ConfusionMatrixDisplay.from_predictions(
        y_test, pred, display_labels=names, cmap="Blues",
        ax=axes[0, j], colorbar=False)
    axes[0, j].set_title(f"{name}\ncounts")
    ConfusionMatrixDisplay.from_predictions(
        y_test, pred, display_labels=names, cmap="Greens", normalize="true",
        values_format=".2f", ax=axes[1, j], colorbar=False)
    axes[1, j].set_title("normalised per true class")
save(fig, "05_confusion_matrices.png")

# ROC + Precision-Recall
fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 6))
for name, proba in probas.items():
    fpr, tpr, _ = roc_curve(y_test, proba)
    a1.plot(fpr, tpr, lw=2, label=f"{name} (AUC={auc(fpr, tpr):.3f})")
    p, r, _ = precision_recall_curve(y_test, proba)
    a2.plot(r, p, lw=2, label=f"{name} (AP={average_precision_score(y_test, proba):.3f})")
a1.plot([0, 1], [0, 1], "k--", label="Random guess")
a1.set(xlabel="False Positive Rate", ylabel="True Positive Rate", title="ROC curves")
a2.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall curves")
a1.legend(loc="lower right")
a2.legend(loc="lower left")
save(fig, "06_roc_and_pr_curves.png")

# metric comparison bars
metric_cols = ["Accuracy", "Precision", "Recall", "F1", "ROC AUC"]
fig, ax = plt.subplots(figsize=(10, 5))
results[metric_cols].T.plot.bar(ax=ax, rot=0, width=.8)
ax.set_ylim(0.85, 1.01)
ax.set_title("Model comparison (test set)")
ax.set_ylabel("Score")
ax.legend(loc="lower right")
save(fig, "07_metric_comparison.png")

# feature importance: RF impurity + LR coefficient magnitude
rf = models["Random Forest"]
imp = pd.Series(rf.feature_importances_, index=X.columns).nlargest(12)[::-1]
lr_coef = pd.Series(
    np.abs(models["Logistic Regression"].named_steps["logisticregression"].coef_[0]),
    index=X.columns).nlargest(12)[::-1]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 6))
imp.plot.barh(ax=a1, color="steelblue")
a1.set_title("Random Forest: top 12 feature importances")
lr_coef.plot.barh(ax=a2, color="darkorange")
a2.set_title("Logistic Regression: top 12 |coefficients| (scaled)")
save(fig, "08_feature_importance.png")

# decision tree diagram
fig, ax = plt.subplots(figsize=(22, 10))
plot_tree(models["Decision Tree"], feature_names=list(X.columns),
          class_names=names, filled=True, rounded=True, fontsize=8, ax=ax)
ax.set_title("Tuned Decision Tree")
save(fig, "09_decision_tree.png")

# learning curve for the tuned Random Forest
sizes, tr_sc, va_sc = learning_curve(
    rf, X, y, cv=cv5, train_sizes=np.linspace(.15, 1, 8),
    scoring="accuracy", n_jobs=-1, random_state=SEED)
fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(sizes, tr_sc.mean(1), "o-", label="Training")
ax.plot(sizes, va_sc.mean(1), "s-", label="Cross-validation")
ax.fill_between(sizes, va_sc.mean(1) - va_sc.std(1), va_sc.mean(1) + va_sc.std(1), alpha=.2)
ax.set(xlabel="Training samples", ylabel="Accuracy", title="Random Forest learning curve")
ax.legend()
save(fig, "10_learning_curve.png")

joblib.dump(models["Random Forest"], f"{OUT}/random_forest_classifier.joblib")


# =====================================================================
# PART B : REGRESSION  (where Linear Regression actually belongs)
# =====================================================================
print("\n" + "=" * 70)
print("PART B : REGRESSION  (Diabetes progression)")
print("=" * 70)

dia = load_diabetes(as_frame=True)
Xr, yr = dia.data, dia.target
Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(Xr, yr, test_size=.2, random_state=SEED)
print(f"Shape {Xr.shape} | target range {yr.min():.0f} to {yr.max():.0f}")

reg_models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": GridSearchCV(
        DecisionTreeRegressor(random_state=SEED),
        {"max_depth": [2, 3, 4, 5, 6], "min_samples_leaf": [5, 10, 20]},
        cv=KFold(5, shuffle=True, random_state=SEED), scoring="r2"),
    "Random Forest": GridSearchCV(
        RandomForestRegressor(random_state=SEED),
        {"n_estimators": [200], "max_depth": [3, 5, 8], "min_samples_leaf": [3, 5, 10]},
        cv=KFold(5, shuffle=True, random_state=SEED), scoring="r2", n_jobs=-1),
}

reg_rows, reg_preds = [], {}
for name, m in reg_models.items():
    m.fit(Xr_tr, yr_tr)
    p = m.predict(Xr_te)
    reg_preds[name] = p
    reg_rows.append({
        "Model": name,
        "R2": r2_score(yr_te, p),
        "RMSE": np.sqrt(mean_squared_error(yr_te, p)),
        "MAE": mean_absolute_error(yr_te, p),
    })
reg_results = pd.DataFrame(reg_rows).set_index("Model").round(4)
reg_results.to_csv(f"{OUT}/regression_results.csv")
print("\n=== Regression comparison ===")
print(reg_results.to_string())

print("\n[Regression plots]")
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
for j, (name, p) in enumerate(reg_preds.items()):
    ax = axes[0, j]
    ax.scatter(yr_te, p, alpha=.7)
    lim = [yr.min(), yr.max()]
    ax.plot(lim, lim, "k--")
    ax.set(xlabel="Actual", ylabel="Predicted",
           title=f"{name}\nR2 = {reg_results.loc[name, 'R2']:.3f}")
    ax = axes[1, j]
    ax.scatter(p, yr_te - p, alpha=.7, color="darkorange")
    ax.axhline(0, color="k", ls="--")
    ax.set(xlabel="Predicted", ylabel="Residual (actual - predicted)",
           title="Residuals")
save(fig, "11_regression_diagnostics.png")

lin = reg_models["Linear Regression"]
coefs = pd.Series(lin.coef_, index=Xr.columns).sort_values()
fig, ax = plt.subplots(figsize=(7, 5))
coefs.plot.barh(ax=ax, color=["#d9534f" if v < 0 else "#5cb85c" for v in coefs])
ax.set_title("Linear Regression coefficients (features are pre-scaled)")
save(fig, "12_linear_coefficients.png")

print(f"\nAll outputs written to ./{OUT}/")
