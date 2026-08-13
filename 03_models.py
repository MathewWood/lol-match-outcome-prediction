# -*- coding: utf-8 -*-
"""
03_models.py

Purpose:
- Train and evaluate four baseline ML models on cleaned 10-minute Diamond LoL data:
  (1) Logistic Regression  -- linear, interpretable via coefficients
  (2) Random Forest        -- ensemble, interpretable via Gini importance
  (3) Gaussian Naive Bayes -- probabilistic baseline
  (4) Decision Tree        -- rule-based, directly visualisable

Input:
- ../data/processed/clean_features.csv

Outputs (console):
- Majority-class baseline accuracy
- Per-model metrics: accuracy, precision, recall, F1, AUC
- Confusion matrices
- Logistic Regression coefficients (top 15 by absolute value)
- Random Forest Gini feature importances (top 15)

Outputs (figures):
- figures/roc_curves.png           -- ROC curves for all four models
- figures/pr_curve.png             -- Precision-Recall curves for all four models
- figures/feature_importance_rf.png -- Random Forest Gini importance bar chart
- figures/feature_importance_lr.png -- Logistic Regression coefficient bar chart
- figures/confusion_matrices.png   -- Confusion matrices for all four models
- figures/decision_tree.png        -- Decision Tree visualisation (top 3 levels)
- figures/shap_summary_lr.png      -- SHAP summary plot (LR, 500 test instances)
- figures/shap_bar_lr.png          -- SHAP mean absolute value bar chart (LR)
"""

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import precision_recall_curve

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import os
import shap

# -----------------------------
# 1) Load cleaned dataset
# -----------------------------
PATH = "../data/processed/clean_features.csv"
df = pd.read_csv(PATH)

print("=== LOAD CHECK ===")
print("Path:", PATH)
print("Shape:", df.shape)

# -----------------------------
# 2) Split features and target
# -----------------------------
TARGET = "blueWins"
if TARGET not in df.columns:
    raise ValueError(f"Target column '{TARGET}' not found in {PATH}")

X = df.drop(columns=[TARGET])
y = df[TARGET].astype(int)

print("\n=== FEATURE / TARGET CHECK ===")
print("X shape:", X.shape)
print("y shape:", y.shape)
print("Target balance (mean):", y.mean())

# -----------------------------
# 3) Train / test split
# -----------------------------
# 80/20 stratified split. stratify=y preserves class balance in both subsets.
# random_state=42 ensures the identical split is reproduced on every run.
# This same split is reused in 04_feature_group_models.py and 05_validation_tuning.py.
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\n=== SPLIT CHECK ===")
print("Train:", X_train.shape, "Test:", X_test.shape)

# -----------------------------
# 4) Majority-class baseline
# -----------------------------
# Predicting the majority class for every instance gives 50.1% accuracy on
# this near-balanced dataset. All trained models must exceed this to be useful.
majority_class = y_train.value_counts().idxmax()
baseline_preds = [majority_class] * len(y_test)
baseline_acc = accuracy_score(y_test, baseline_preds)

print("\n--- Majority-class baseline ---")
print("Majority class:", majority_class)
print("Accuracy:", baseline_acc)

# Reusable evaluation function — keeps metric computation consistent across models
def evaluate_model(name, y_true, y_pred):
    print(f"\n--- {name} ---")
    print("Accuracy :", accuracy_score(y_true, y_pred))
    print("Precision:", precision_score(y_true, y_pred, zero_division=0))
    print("Recall   :", recall_score(y_true, y_pred, zero_division=0))
    print("F1-score :", f1_score(y_true, y_pred, zero_division=0))
    print("\nConfusion matrix:")
    print(confusion_matrix(y_true, y_pred))
    print("\nClassification report:")
    print(classification_report(y_true, y_pred, zero_division=0))

# -----------------------------
# 5) Logistic Regression
# -----------------------------
# Wrapped in a Pipeline with StandardScaler.
# Scaling is necessary because the L2 regularisation penalty is sensitive to
# feature magnitude — without it, coefficients for features with different
# scales cannot be meaningfully compared.
# Using a Pipeline ensures the scaler is fitted only on training data,
# preventing data leakage into the test set or cross-validation folds.
# max_iter=5000 to ensure convergence (default of 100 produces warnings).
lr = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=5000, random_state=42)
)

lr.fit(X_train, y_train)
lr_preds = lr.predict(X_test)

evaluate_model("Logistic Regression (StandardScaler)", y_test, lr_preds)

# Probabilities for ROC/AUC — requires predict_proba, not predict
lr_probs = lr.predict_proba(X_test)[:, 1]
lr_auc = roc_auc_score(y_test, lr_probs)
print("\nLogistic Regression AUC:", lr_auc)

lr_fpr, lr_tpr, _ = roc_curve(y_test, lr_probs)

# Coefficients live inside the pipeline's logistic regression step
lr_model = lr.named_steps["logisticregression"]
coef = pd.Series(lr_model.coef_[0], index=X.columns).sort_values(key=abs, ascending=False)

print("\nTop Logistic Regression coefficients (by absolute value):")
print(coef.head(15))

# -----------------------------
# 6) Random Forest
# -----------------------------
# Ensemble of 300 decision trees trained on bootstrap samples with random
# feature subsets at each split. Captures non-linear relationships and
# produces Gini-based feature importance as a by-product of training.
# n_jobs=-1 enables parallel training across all available CPU cores.
# No scaling required — tree-based models are scale-invariant.
rf = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    n_jobs=-1
)

rf.fit(X_train, y_train)
rf_preds = rf.predict(X_test)

evaluate_model("Random Forest", y_test, rf_preds)

rf_probs = rf.predict_proba(X_test)[:, 1]
rf_auc = roc_auc_score(y_test, rf_probs)
print("\nRandom Forest AUC:", rf_auc)

rf_fpr, rf_tpr, _ = roc_curve(y_test, rf_probs)

importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)

print("\nTop Random Forest feature importances:")
print(importances.head(15))

# -----------------------------
# 7) Gaussian Naive Bayes
# -----------------------------
# Probabilistic classifier assuming Gaussian feature distributions and
# conditional independence between features given the class label.
# Both assumptions are violated in this dataset (correlated features,
# non-Gaussian distributions for low-count variables), but NB often
# performs competitively despite this and provides a useful comparison point.
# No hyperparameters require tuning.
nb = GaussianNB()

nb.fit(X_train, y_train)
nb_preds = nb.predict(X_test)

evaluate_model("Naive Bayes", y_test, nb_preds)

nb_probs = nb.predict_proba(X_test)[:, 1]
nb_auc = roc_auc_score(y_test, nb_probs)
print("\nNaive Bayes AUC:", nb_auc)

nb_fpr, nb_tpr, _ = roc_curve(y_test, nb_probs)

# -----------------------------
# 8) Decision Tree
# -----------------------------
# Single tree constrained to max_depth=5 for interpretability.
# A deeper tree would overfit; depth 5 produces a structure that can be
# visualised in full and whose decision rules can be inspected directly.
# The tradeoff with Random Forest illustrates the cost of interpretability
# constraints on tree-based models.
dt = DecisionTreeClassifier(
    max_depth=5,
    random_state=42
)

dt.fit(X_train, y_train)
dt_preds = dt.predict(X_test)

evaluate_model("Decision Tree", y_test, dt_preds)

dt_probs = dt.predict_proba(X_test)[:, 1]
dt_auc = roc_auc_score(y_test, dt_probs)
print("\nDecision Tree AUC:", dt_auc)

dt_fpr, dt_tpr, _ = roc_curve(y_test, dt_probs)

# -----------------------------
# 9) ROC Curve plot (all models)
# -----------------------------
plt.figure()
plt.plot(lr_fpr, lr_tpr, label=f"Logistic Regression (AUC={lr_auc:.3f})")
plt.plot(rf_fpr, rf_tpr, label=f"Random Forest (AUC={rf_auc:.3f})")
plt.plot(nb_fpr, nb_tpr, label=f"Naive Bayes (AUC={nb_auc:.3f})")
plt.plot(dt_fpr, dt_tpr, label=f"Decision Tree (AUC={dt_auc:.3f})")
plt.plot([0, 1], [0, 1], linestyle="--", label="Random guess")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves (10-minute Diamond LoL Win Prediction Models)")
plt.legend()
plt.tight_layout()
os.makedirs("figures", exist_ok=True)
plt.savefig("figures/roc_curves.png", dpi=200, bbox_inches="tight")
plt.close()
print("\nSaved ROC plot to figures/roc_curves.png")

# -----------------------------
# 10) Precision-Recall curve
# -----------------------------
plt.figure()

for name, probs in [
    ("Logistic Regression", lr_probs),
    ("Random Forest", rf_probs),
    ("Naive Bayes", nb_probs),
    ("Decision Tree", dt_probs),
]:
    precision, recall, _ = precision_recall_curve(y_test, probs)
    plt.plot(recall, precision, label=name)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.legend()
plt.tight_layout()
plt.savefig("figures/pr_curve.png", dpi=200)
plt.close()

print("Saved PR curve.")

# -----------------------------
# 11) Feature importance plot (Random Forest)
# -----------------------------
top_features = importances.head(15)

plt.figure(figsize=(8, 6))
top_features.sort_values().plot(kind="barh")
plt.title("Top Random Forest Feature Importances")
plt.xlabel("Importance")
plt.tight_layout()

plt.savefig("figures/feature_importance_rf.png", dpi=200)
plt.close()

print("Saved Random Forest feature importance plot.")

# -----------------------------
# 12) Logistic Regression coefficient plot
# -----------------------------
top_lr = coef.head(15).sort_values()

plt.figure(figsize=(8, 6))
top_lr.plot(kind="barh")
plt.title("Top Logistic Regression Coefficients")
plt.xlabel("Coefficient Value")
plt.tight_layout()

plt.savefig("figures/feature_importance_lr.png", dpi=200)
plt.close()

print("Saved Logistic Regression coefficient plot.")

# -----------------------------
# 13) Confusion matrix figures
# -----------------------------
fig, axes = plt.subplots(1, 4, figsize=(18, 4))

for ax, model, name in zip(
    axes,
    [lr, rf, nb, dt],
    ["Logistic Regression", "Random Forest", "Naive Bayes", "Decision Tree"]
):
    ConfusionMatrixDisplay.from_estimator(
        model,
        X_test,
        y_test,
        ax=ax,
        colorbar=False,
        im_kw={"vmin": 0, "vmax": 750}
    )
    ax.set_title(name)

plt.tight_layout()
plt.savefig("figures/confusion_matrices.png", dpi=200)
plt.close()

print("Saved confusion matrix figure.")

# -----------------------------
# 14) Decision Tree visualisation
# -----------------------------
# Visualised to max_depth=3 for readability; full tree depth is 5.
# Root split on redAvgLevel is consistent with feature importance rankings.
plt.figure(figsize=(20, 10))
plot_tree(
    dt,
    feature_names=X.columns,
    class_names=["Loss", "Win"],
    filled=True,
    max_depth=3
)
plt.title("Decision Tree (Top Levels)")
plt.savefig("figures/decision_tree.png", dpi=200)
plt.close()

print("Saved decision tree visualisation.")

# ==============================
# 15) SHAP Feature Interpretation
# ==============================
# SHAP (SHapley Additive exPlanations) assigns each feature a contribution
# score for each individual prediction, capturing direction and magnitude.
# Applied to Logistic Regression as it is the best-performing model.
#
# A permutation-based explainer is used with the full pipeline's predict_proba
# method so that scaling is applied correctly inside the explainer.
# Limited to 500 test instances for runtime; full test set would be slow.
print("\n=== SHAP INTERPRETATION (LOGISTIC REGRESSION) ===")

X_sample = X_test.sample(500, random_state=42)

explainer = shap.Explainer(lr.predict_proba, X_sample)
shap_values = explainer(X_sample)

# Summary plot for class 1 (blue win) — shows direction and magnitude per instance
shap.summary_plot(
    shap_values[:, :, 1],
    X_sample,
    show=False
)
plt.tight_layout()
plt.savefig("figures/shap_summary_lr.png", dpi=200, bbox_inches="tight")
plt.close()

print("Saved SHAP summary plot.")

# Bar plot — mean absolute SHAP values per feature
shap.plots.bar(
    shap_values[:, :, 1],
    show=False
)
plt.tight_layout()
plt.savefig("figures/shap_bar_lr.png", dpi=200, bbox_inches="tight")
plt.close()

print("Saved SHAP bar plot.")