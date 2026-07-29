# audio-engagement-predictor

Predicting **podcast listening time** (regression) on a Kaggle Playground dataset — an end-to-end ML notebook: EDA, data cleaning, feature engineering and model comparison.

📓 Notebook: [`podcast-listening-time.ipynb`](podcast-listening-time.ipynb)

## Problem

Given podcast episode metadata (episode length, genre, publication time, host/guest popularity, number of ads, …), predict `Listening_Time_minutes` for each episode.

## Approach

**Data cleaning & feature engineering**
- Missing `Episode_Length_minutes` (~11%) and ads count imputed with the median instead of dropping rows
- Missing guest popularity ≠ zero popularity — added a `has_guest` indicator column instead of naive imputation
- `Podcast_Name` encoded as name length; episode numbers extracted from `Episode_Title`; remaining categoricals one-hot encoded
- Out-of-range values clipped (percentages capped at 100, implausible ad counts bounded)

**Models** (train/validation split, scaled features where needed)

| Model | Validation RMSE |
|---|---|
| Ridge regression (baseline) | 13.31 |
| Random Forest (100 trees, max_depth 15) | **12.94** |

Also experimented with log-transformed episode length as a feature.

## Stack

Python · Pandas · NumPy · scikit-learn · Matplotlib / Seaborn · Jupyter
