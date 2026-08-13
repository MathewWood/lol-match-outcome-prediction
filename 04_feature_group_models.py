# -*- coding: utf-8 -*-
"""
04_feature_group_models.py

Purpose:
- Compare three feature subsets to test whether objective captures or
  combat/economic statistics are more predictive of match outcome at 10 minutes.

Three conditions:
  A) Objectives only     -- 8 features: dragons, heralds, elite monsters, towers (both teams)
  B) Combat + Economic   -- 18 features: kills, deaths, assists, first blood, minions,
                            jungle minions, avg level, wards placed, wards destroyed (both teams)
  C) Full feature set    -- all 26 features (reference condition)

All four models are trained and evaluated in each condition:
  - Logistic Regression (with StandardScaler pipeline)
  - Random Forest
  - Gaussian Naive Bayes
  - Decision Tree

Input:
- ../data/processed/clean_features.csv

Outputs:
- Console metrics table for each model and feature group combination
- figures/roc_objectives.png       -- ROC curves, objectives-only condition
- figures/roc_combat_economy.png   -- ROC curves, combat+economic condition
- figures/roc_full_features.png    -- ROC curves, full feature set condition
"""

import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, roc_curve
)

# -----------------------------
# 1) Load cleaned dataset
# -----------------------------
PATH = "../data/processed/clean_features.csv"
df = pd.read_csv(PATH)

TARGET = "blueWins"
if TARGET not in df.columns:
    raise ValueError(f"Target column '{TARGET}' not found in {PATH}")

X_all = df.drop(columns=[TARGET])
y = df[TARGET].astype(int)

print("=== LOAD CHECK ===")
print("Path:", PATH)
print("Shape:", df.shape)
print("Target balance (mean):", y.mean())

# -----------------------------
# 2) Define feature groups
# -----------------------------
# Objective features: strategic map control through neutral monster kills
# and structural damage. Eight columns (four per team).
objective_features = [
    "blueDragons", "blueHeralds", "blueEliteMonsters", "blueTowersDestroyed",
    "redDragons", "redHeralds", "redEliteMonsters", "redTowersDestroyed",
]

# Combat, economic, and vision features: everything not in the objective list.
# Covers kills, deaths, assists, first blood, minion farming, avg level,
# wards placed, and wards destroyed for both teams (18 features).
combat_econ_features = [c for c in X_all.columns if c not in objective_features]

# Full set used as the reference condition
full_features = list(X_all.columns)

# Verify all expected columns exist before running experiments
def ensure_features_exist(name, feat_list):
    missing = [c for c in feat_list if c not in X_all.columns]
    if missing:
        raise ValueError(f"{name}: Missing features: {missing}")

ensure_features_exist("Objectives", objective_features)
ensure_features_exist("Combat+Econ", combat_econ_features)
ensure_features_exist("Full", full_features)

feature_groups = {
    "Objectives only": objective_features,
    "Combat, Economic and Vision": combat_econ_features,
    "Full (all features)": full_features,
}

# -----------------------------
# 3) Train/test split
# -----------------------------
# Same split as 03_models.py (random_state=42, stratify=y) so that
# performance differences reflect feature content, not data partitioning.
X_train_all, X_test_all, y_train, y_test = train_test_split(
    X_all, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\n=== SPLIT CHECK ===")
print("Train:", X_train_all.shape, "Test:", X_test_all.shape)

# -----------------------------
# 4) Metric helper
# -----------------------------
def evaluate(y_true, y_pred, y_prob):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "AUC": roc_auc_score(y_true, y_prob),
    }

results = []

# -----------------------------
# 5) Run experiments
# -----------------------------
for group_name, feats in feature_groups.items():
    X_train = X_train_all[feats]
    X_test = X_test_all[feats]
    roc_data_group = []

    print(f"\n\n==============================")
    print(f"FEATURE GROUP: {group_name}")
    print(f"Num features: {len(feats)}")
    print(f"==============================")

    # Logistic Regression — StandardScaler pipeline (same config as 03_models.py)
    lr = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=5000, random_state=42)
    )
    lr.fit(X_train, y_train)
    lr_pred = lr.predict(X_test)
    lr_prob = lr.predict_proba(X_test)[:, 1]
    lr_metrics = evaluate(y_test, lr_pred, lr_prob)

    print("\n--- Logistic Regression ---")
    for k, v in lr_metrics.items():
        print(f"{k:>9}: {v:.4f}")
    print("Confusion matrix:")
    print(confusion_matrix(y_test, lr_pred))

    fpr, tpr, _ = roc_curve(y_test, lr_prob)
    roc_data_group.append((f"Logistic Regression (AUC={lr_metrics['AUC']:.3f})", fpr, tpr))
    results.append({"FeatureGroup": group_name, "Model": "Logistic Regression", **lr_metrics})

    # Random Forest — 300 estimators (same config as 03_models.py)
    rf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    rf_prob = rf.predict_proba(X_test)[:, 1]
    rf_metrics = evaluate(y_test, rf_pred, rf_prob)

    print("\n--- Random Forest ---")
    for k, v in rf_metrics.items():
        print(f"{k:>9}: {v:.4f}")
    print("Confusion matrix:")
    print(confusion_matrix(y_test, rf_pred))

    fpr, tpr, _ = roc_curve(y_test, rf_prob)
    roc_data_group.append((f"Random Forest (AUC={rf_metrics['AUC']:.3f})", fpr, tpr))
    results.append({"FeatureGroup": group_name, "Model": "Random Forest", **rf_metrics})

    # Naive Bayes — default settings
    nb = GaussianNB()
    nb.fit(X_train, y_train)
    nb_pred = nb.predict(X_test)
    nb_prob = nb.predict_proba(X_test)[:, 1]
    nb_metrics = evaluate(y_test, nb_pred, nb_prob)

    print("\n--- Naive Bayes ---")
    for k, v in nb_metrics.items():
        print(f"{k:>9}: {v:.4f}")
    print("Confusion matrix:")
    print(confusion_matrix(y_test, nb_pred))

    fpr, tpr, _ = roc_curve(y_test, nb_prob)
    roc_data_group.append((f"Naive Bayes (AUC={nb_metrics['AUC']:.3f})", fpr, tpr))
    results.append({"FeatureGroup": group_name, "Model": "Naive Bayes", **nb_metrics})

    # Decision Tree — max_depth=5 (same config as 03_models.py)
    dt = DecisionTreeClassifier(max_depth=5, random_state=42)
    dt.fit(X_train, y_train)
    dt_pred = dt.predict(X_test)
    dt_prob = dt.predict_proba(X_test)[:, 1]
    dt_metrics = evaluate(y_test, dt_pred, dt_prob)

    print("\n--- Decision Tree ---")
    for k, v in dt_metrics.items():
        print(f"{k:>9}: {v:.4f}")
    print("Confusion matrix:")
    print(confusion_matrix(y_test, dt_pred))

    fpr, tpr, _ = roc_curve(y_test, dt_prob)
    roc_data_group.append((f"Decision Tree (AUC={dt_metrics['AUC']:.3f})", fpr, tpr))
    results.append({"FeatureGroup": group_name, "Model": "Decision Tree", **dt_metrics})

    # Save ROC plot for this feature group
    plt.figure()
    for label, fpr, tpr in roc_data_group:
        plt.plot(fpr, tpr, label=label)

    plt.plot([0, 1], [0, 1], linestyle="--", label="Random guess")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curves - {group_name}")
    plt.legend(fontsize=8)
    plt.tight_layout()

    os.makedirs("figures", exist_ok=True)

    if group_name == "Objectives only":
        out_path = "figures/roc_objectives.png"
    elif group_name == "Combat, Economic and Vision":
        out_path = "figures/roc_combat_economy.png"
    else:
        out_path = "figures/roc_full_features.png"

    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()

    print(f"\nSaved ROC plot to: {out_path}")

# -----------------------------
# 6) Summary results table
# -----------------------------
results_df = pd.DataFrame(results)
print("\n\n=== SUMMARY RESULTS TABLE ===")
print(results_df.sort_values(["FeatureGroup", "Model"]).to_string(index=False))