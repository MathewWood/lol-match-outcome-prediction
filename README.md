# Predicting Match Outcomes Using Early-Game Statistics in Diamond-Ranked League of Legends

Final-year BSc Computer Science dissertation project (Aberystwyth University) investigating whether the first 10 minutes of a ranked League of Legends match can predict its outcome.

**Grade: 73%**

## Overview

Using ~9,800 Diamond-ranked match records, this project trains and compares four classification models to predict match winners from early-game statistics alone (gold, kills, objectives, vision, etc. at the 10-minute mark).

- **Data cleaning & feature engineering** — `01_cleaning.py`
- **Exploratory analysis & visualisation** — `02_visualisation.py`
- **Model training & comparison** — `03_models.py` (Logistic Regression, Random Forest, Gaussian Naive Bayes, Decision Tree)
- **Feature group comparison** — `04_feature_group_models.py` (objectives vs. combat/economy features)
- **Cross-validation & hyperparameter tuning** — `05_validation_tuning.py`

**Best result:** Logistic Regression, AUC = 0.80

## Tech stack

Python, Pandas, NumPy, scikit-learn, Matplotlib, Seaborn

## Repo structure

```
├── 01_cleaning.py
├── 02_visualisation.py
├── 03_models.py
├── 04_feature_group_models.py
├── 05_validation_tuning.py
├── data/
│   ├── raw/            # source dataset (Kaggle)
│   └── processed/      # cleaned feature set
├── figures/             # generated plots (ROC curves, feature importance, etc.)
└── Report.pdf           # full dissertation writeup
```

## Running the code

Requires Python 3 with pandas, numpy, scikit-learn, matplotlib, seaborn installed. Run the scripts in numeric order — each stage reads outputs from the previous one.

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
python 01_cleaning.py
python 02_visualisation.py
python 03_models.py
python 04_feature_group_models.py
python 05_validation_tuning.py
```

## Data source

[League of Legends Diamond Ranked Games (10 min)](https://www.kaggle.com/datasets/bobbyscience/league-of-legends-diamond-ranked-games-10-min) — Kaggle.

## Author

Mathew Wood — BSc Computer Science, Aberystwyth University (2026)
