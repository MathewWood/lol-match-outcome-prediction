# -*- coding: utf-8 -*-
"""
05_validation_tuning.py
 
Purpose:
- Tune hyperparameters for Logistic Regression, Random Forest, and Decision Tree
  using GridSearchCV with five-fold stratified cross-validation (AUC scoring)
- Evaluate all four tuned models using cross-validation (accuracy, F1, AUC)
- Compare Logistic Regression and Random Forest using a Wilcoxon signed-rank test
  on their five paired fold-level AUC scores
 
Note: Gaussian Naive Bayes has no meaningful hyperparameters and is evaluated
at its default configuration throughout.
 
Input:
- ../data/processed/clean_features.csv
 
Outputs (console):
- Best hyperparameters for LR, RF, and DT
- Cross-validated accuracy, F1, and AUC for all four models (mean +/- std)
- Fold-by-fold AUC scores for all four models
- Wilcoxon signed-rank test statistic and p-value (LR vs RF)
 
Outputs (figures):
- figures/cv_auc_boxplot.png  -- AUC distribution across folds (all models)
- figures/cv_auc_bar.png      -- Mean AUC with standard deviation error bars
"""
 
import os
import pandas as pd
import matplotlib.pyplot as plt
 
from sklearn.model_selection import StratifiedKFold, GridSearchCV, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
 
from scipy.stats import wilcoxon

# -----------------------------
# 1) Load data
# -----------------------------
PATH = "../data/processed/clean_features.csv"
df = pd.read_csv(PATH)

TARGET = "blueWins"
X = df.drop(columns=[TARGET])
y = df[TARGET].astype(int)

print("=== LOAD CHECK ===")
print("Path:", PATH)
print("Shape:", df.shape)
print("X shape:", X.shape)
print("y mean:", y.mean())

# -----------------------------
# 2) Cross-validation setup
# -----------------------------
# StratifiedKFold preserves class balance in each fold.
# shuffle=True and random_state=42 ensure reproducible fold assignment.
# Five folds used throughout — for both GridSearchCV and final evaluation.
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42) # fixed seed for reproducibility

# -----------------------------
# 3) Define base models
# -----------------------------
lr_pipeline = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=5000, random_state=42)
)

rf_model = RandomForestClassifier(
    random_state=42,
    n_jobs=-1
)

nb_model = GaussianNB() # no tuning required

dt_model = DecisionTreeClassifier(
    random_state=42
)

# -----------------------------
# 4) Parameter grids
# -----------------------------
# LR: C controls inverse regularisation strength.
# Smaller C = stronger regularisation. Grid searches from strong to weak.
lr_param_grid = {
    "logisticregression__C": [0.01, 0.1, 1, 10, 100]
}

# RF: depth and node size constraints act as regularisation.
# n_estimators of 500 provides stable importance estimates.
rf_param_grid = {
    "n_estimators": [200, 300, 500],
    "max_depth": [None, 5, 10, 20],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4]
}

# DT: depth constraint balances interpretability against capacity.
dt_param_grid = {
    "max_depth": [3, 5, 10, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4]
}

# -----------------------------
# 5) Grid search - Logistic Regression
# -----------------------------
print("\n=== GRID SEARCH: LOGISTIC REGRESSION ===")
lr_grid = GridSearchCV(
    estimator=lr_pipeline,
    param_grid=lr_param_grid,
    scoring="roc_auc",
    cv=cv,
    n_jobs=-1
)
lr_grid.fit(X, y)

print("Best LR params:", lr_grid.best_params_)
print("Best LR CV AUC:", lr_grid.best_score_)

best_lr = lr_grid.best_estimator_

# -----------------------------
# 6) Grid search - Random Forest
# -----------------------------
print("\n=== GRID SEARCH: RANDOM FOREST ===")
rf_grid = GridSearchCV(
    estimator=rf_model,
    param_grid=rf_param_grid,
    scoring="roc_auc",
    cv=cv,
    n_jobs=-1
)
rf_grid.fit(X, y)

print("Best RF params:", rf_grid.best_params_)
print("Best RF CV AUC:", rf_grid.best_score_)

best_rf = rf_grid.best_estimator_

# -----------------------------
# 7) Grid search - Decision Tree
# -----------------------------
print("\n=== GRID SEARCH: DECISION TREE ===")
dt_grid = GridSearchCV(
    estimator=dt_model,
    param_grid=dt_param_grid,
    scoring="roc_auc",
    cv=cv,
    n_jobs=-1
)
dt_grid.fit(X, y)

print("Best DT params:", dt_grid.best_params_)
print("Best DT CV AUC:", dt_grid.best_score_)

best_dt = dt_grid.best_estimator_

# -----------------------------
# 8) Cross-validated evaluation
# -----------------------------
# Evaluate tuned models across all five folds using three metrics.
# cross_validate returns per-fold scores, allowing mean and std to be computed.
scoring = {
    "accuracy": "accuracy",
    "f1": "f1",
    "auc": "roc_auc"
}

print("\n=== CROSS-VALIDATED SCORES ===")
lr_cv = cross_validate(best_lr, X, y, cv=cv, scoring=scoring, n_jobs=-1)
rf_cv = cross_validate(best_rf, X, y, cv=cv, scoring=scoring, n_jobs=-1)
nb_cv = cross_validate(nb_model, X, y, cv=cv, scoring=scoring, n_jobs=-1)
dt_cv = cross_validate(best_dt, X, y, cv=cv, scoring=scoring, n_jobs=-1)

print("\nLogistic Regression")
print("Accuracy:", lr_cv["test_accuracy"].mean(), "+/-", lr_cv["test_accuracy"].std())
print("F1      :", lr_cv["test_f1"].mean(), "+/-", lr_cv["test_f1"].std())
print("AUC     :", lr_cv["test_auc"].mean(), "+/-", lr_cv["test_auc"].std())

print("\nRandom Forest")
print("Accuracy:", rf_cv["test_accuracy"].mean(), "+/-", rf_cv["test_accuracy"].std())
print("F1      :", rf_cv["test_f1"].mean(), "+/-", rf_cv["test_f1"].std())
print("AUC     :", rf_cv["test_auc"].mean(), "+/-", rf_cv["test_auc"].std())

print("\nNaive Bayes")
print("Accuracy:", nb_cv["test_accuracy"].mean(), "+/-", nb_cv["test_accuracy"].std())
print("F1      :", nb_cv["test_f1"].mean(), "+/-", nb_cv["test_f1"].std())
print("AUC     :", nb_cv["test_auc"].mean(), "+/-", nb_cv["test_auc"].std())

print("\nDecision Tree")
print("Accuracy:", dt_cv["test_accuracy"].mean(), "+/-", dt_cv["test_accuracy"].std())
print("F1      :", dt_cv["test_f1"].mean(), "+/-", dt_cv["test_f1"].std())
print("AUC     :", dt_cv["test_auc"].mean(), "+/-", dt_cv["test_auc"].std())

# -----------------------------
# 9) Wilcoxon signed-rank test on fold AUCs
# -----------------------------
# Applied to the five paired fold-level AUC scores of LR vs RF.
# These two models are compared because they produced the highest AUC values.
#
# Wilcoxon is used instead of a paired t-test because five observations provide
# no reliable basis for assuming normality, which the t-test requires.
# alpha = 0.05 defined as the significance threshold prior to testing.
lr_auc_scores = lr_cv["test_auc"]
rf_auc_scores = rf_cv["test_auc"]
nb_auc_scores = nb_cv["test_auc"]
dt_auc_scores = dt_cv["test_auc"]

print("\n=== FOLD-BY-FOLD AUC SCORES ===")
print("LR AUC folds:", lr_auc_scores)
print("RF AUC folds:", rf_auc_scores)
print("NB AUC folds:", nb_auc_scores)
print("DT AUC folds:", dt_auc_scores)

wilcox_stat, p_value = wilcoxon(lr_auc_scores, rf_auc_scores)

print("\n=== WILCOXON SIGNED-RANK TEST (AUC) ===")
print("Wilcoxon statistic:", wilcox_stat)
print("p-value           :", p_value)

# A statistic of 0.0 means LR outperformed RF on all five folds.
# p = 0.0625 does not reach significance at alpha = 0.05 — most likely
# due to limited statistical power with only five paired observations.
if p_value < 0.05:
    print("Result: Difference is statistically significant (p < 0.05)")
else:
    print("Result: Difference is NOT statistically significant (p >= 0.05)")

# -----------------------------
# 10) Save validation plots
# -----------------------------
os.makedirs("figures", exist_ok=True)

# Boxplot: AUC distribution across folds for all four models
plt.figure(figsize=(6, 5))
plt.boxplot(
    [lr_auc_scores, rf_auc_scores, nb_auc_scores, dt_auc_scores],
    tick_labels=["Logistic Regression", "Random Forest", "Naive Bayes", "Decision Tree"]
)
plt.ylabel("AUC")
plt.title("Cross-Validated AUC Comparison")
plt.tight_layout()
plt.savefig("figures/cv_auc_boxplot.png", dpi=200, bbox_inches="tight")
plt.close()

# Bar chart: mean AUC with standard deviation error bars
lr_mean = lr_auc_scores.mean()
lr_std = lr_auc_scores.std()
rf_mean = rf_auc_scores.mean()
rf_std = rf_auc_scores.std()
nb_mean = nb_auc_scores.mean()
nb_std = nb_auc_scores.std()
dt_mean = dt_auc_scores.mean()
dt_std = dt_auc_scores.std()

plt.figure(figsize=(6, 5))
plt.bar(
    ["Logistic Regression", "Random Forest", "Naive Bayes", "Decision Tree"],
    [lr_mean, rf_mean, nb_mean, dt_mean],
    yerr=[lr_std, rf_std, nb_std, dt_std],
    capsize=5
)
plt.ylabel("Mean AUC")
plt.title("Mean Cross-Validated AUC (± SD)")
plt.tight_layout()
plt.savefig("figures/cv_auc_bar.png", dpi=200, bbox_inches="tight")
plt.close()

print("\nSaved figures:")
print("- figures/cv_auc_boxplot.png")
print("- figures/cv_auc_bar.png")