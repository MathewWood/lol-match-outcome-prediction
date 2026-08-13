# -*- coding: utf-8 -*-
"""
02_visualisation.py

Purpose:
- Generate exploratory visualisations for the cleaned 10-minute Diamond LoL dataset
- Inspect class balance, feature distributions, and feature correlations before modelling

Input:
- ../data/processed/clean_features.csv

Outputs:
- figures/win_distribution.png       -- class balance bar chart (blueWins)
- figures/feature_distributions.png  -- histogram grid for all 26 features
- figures/correlation_heatmap.png    -- Pearson correlation heatmap (features + target)
"""

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

os.makedirs("figures", exist_ok=True)

# Load cleaned dataset produced by 01_cleaning.py
df = pd.read_csv("../data/processed/clean_features.csv")

print("Loaded:", df.shape)

# -----------------------------
# 1) Class balance plot
# -----------------------------
# Confirms near-equal split between wins (1) and losses (0).
# A heavily imbalanced target would require resampling before training.
plt.figure()
sns.countplot(x="blueWins", data=df)
plt.title("Win Distribution (Blue Team)")
plt.savefig("figures/win_distribution.png")
plt.close()

# -----------------------------
# 2) Feature distribution histograms
# -----------------------------
# Shows the distribution shape for all 26 features simultaneously.
# Continuous features (minion counts, gold per min) are approximately normal.
# Low-count discrete features (dragons, towers) are right-skewed with most
# values at zero or one, which partly explains their limited predictive power.
df.hist(figsize=(14, 10), bins=20)
plt.tight_layout()
plt.savefig("figures/feature_distributions.png")
plt.close()

# -----------------------------
# 3) Pearson correlation heatmap
# -----------------------------
# Reveals correlations between all features and the target variable.
# Key observations:
#   - Mirrored blue/red features are strongly correlated (e.g. blueKills / redDeaths)
#   - Combat features (kills, deaths, assists) are moderately correlated within each team
# This correlation structure informed the decision to apply L2 regularisation
# to Logistic Regression, since high multicollinearity can destabilise
# unregularised linear models.
plt.figure(figsize=(12, 10))
corr = df.corr(numeric_only=True)
sns.heatmap(corr, cmap="coolwarm", center=0, square=True)
plt.title("Feature Correlation Heatmap")
plt.savefig("figures/correlation_heatmap.png")
plt.close()

print("Visualisation complete. Figures saved to figures/")