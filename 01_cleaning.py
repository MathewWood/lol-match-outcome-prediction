# -*- coding: utf-8 -*-
"""
01_cleaning.py

Purpose:
- Load the Diamond 10-minute LoL dataset from the raw CSV
- Run data quality checks: shape, data types, missing values, duplicates
- Remove the non-predictive gameId identifier column
- Define the feature set (X) and target (y) explicitly by column name
- Save the cleaned dataset for use in all subsequent scripts

Input:
- ../data/raw/high_diamond_ranked_10min.csv

Output:
- ../data/processed/clean_features.csv
"""

import pandas as pd
import os

# -----------------------------
# 1) Load data
# -----------------------------
PATH = "../data/raw/high_diamond_ranked_10min.csv"
df = pd.read_csv(PATH)

print("=== LOAD CHECK ===")
print("Path:", PATH)
print("Shape:", df.shape)
print("Columns:", len(df.columns))

# -----------------------------
# 2) Basic sanity checks
# -----------------------------
print("\n=== DATA TYPES (summary) ===")
print(df.dtypes.value_counts())

print("\n=== MISSING VALUES (top 10) ===")
missing = df.isnull().sum().sort_values(ascending=False)
print(missing.head(10))

# Check duplicates (whole rows)
dup_rows = df.duplicated().sum()
print("\n=== DUPLICATE ROWS ===")
print("Duplicate rows:", dup_rows)

# Check duplicate gameId values (should be unique per match)
if "gameId" in df.columns:
    dup_gameids = df["gameId"].duplicated().sum()
    print("Duplicate gameId:", dup_gameids)

# -----------------------------
# 3) Target sanity check
# -----------------------------
print("\n=== TARGET CHECK (blueWins) ===")
if "blueWins" not in df.columns:
    raise ValueError("Target column 'blueWins' not found.")

print(df["blueWins"].value_counts(dropna=False))
print("Class balance (mean):", df["blueWins"].mean())  # proportion of wins (1s)

# Cast to int for compatibility with scikit-learn classifiers
df["blueWins"] = df["blueWins"].astype(int)

# -----------------------------
# 4) Drop non-predictive ID columns
# -----------------------------
# gameId is a match identifier with no predictive value.
# Including it risks the model finding spurious patterns in ID values.
drop_cols = []
for c in ["gameId"]:
    if c in df.columns:
        drop_cols.append(c)

df = df.drop(columns=drop_cols)
print("\n=== DROPPED COLUMNS ===")
print(drop_cols if drop_cols else "None")

# -----------------------------
# 5) Define feature set explicitly
# -----------------------------
# Features are defined by an explicit list rather than retaining all columns.
# This makes the feature selection transparent and reproducible, and prevents
# future changes to the raw file from silently altering the feature set.
#
# 26 features covering both teams across four categories:
#   Combat:    kills, deaths, assists, first blood
#   Economic:  total minions killed, jungle minions killed, avg player level
#   Objective: dragons, heralds, elite monsters, towers destroyed
#   Vision:    wards placed, wards destroyed
feature_cols = [
    "blueWardsPlaced", "blueWardsDestroyed",
    "blueFirstBlood",
    "blueDragons", "blueHeralds",
    "blueTowersDestroyed",
    "blueEliteMonsters",
    "blueKills", "blueDeaths", "blueAssists",
    "blueTotalJungleMinionsKilled", "blueTotalMinionsKilled",
    "blueAvgLevel",

    "redWardsPlaced", "redWardsDestroyed",
    "redFirstBlood",
    "redDragons", "redHeralds",
    "redTowersDestroyed",
    "redEliteMonsters",
    "redKills", "redDeaths", "redAssists",
    "redTotalJungleMinionsKilled", "redTotalMinionsKilled",
    "redAvgLevel",
]

# Verify all expected columns exist before proceeding
missing_features = [c for c in feature_cols if c not in df.columns]
if missing_features:
    raise ValueError(f"These feature columns are missing from the dataset: {missing_features}")

X = df[feature_cols].copy()
y = df["blueWins"].copy()

print("\n=== FEATURE MATRIX CHECK ===")
print("X shape:", X.shape)
print("y shape:", y.shape)

# -----------------------------
# 6) Range sanity checks
# -----------------------------
# Basic check that key columns contain plausible ten-minute values
print("\n=== BASIC RANGE CHECKS (min/max) ===")
quick_cols = ["blueKills", "redKills", "blueDragons", "redDragons", "blueTowersDestroyed", "redTowersDestroyed"]
for c in quick_cols:
    if c in X.columns:
        print(f"{c:>22}: min={X[c].min()} max={X[c].max()}")

# -----------------------------
# 7) Save cleaned dataset
# -----------------------------
OUT_PATH = "../data/processed/clean_features.csv"

# Save features + target together for use by all subsequent scripts
clean_df = X.copy()
clean_df["blueWins"] = y.values

os.makedirs("../data/processed", exist_ok=True)

clean_df.to_csv(OUT_PATH, index=False)
print("\n=== SAVED CLEAN DATA ===")
print("Saved to:", OUT_PATH)

print("\nCleaning complete. Next step: 02_visualisation.py")