"""
=======================================================
  FILE: data_preprocessing.py
  PURPOSE: Clean and prepare raw data for ML models
=======================================================

📚 BEGINNER LESSON — What is Preprocessing?
--------------------------------------------
Raw data is messy. Models need clean, numerical data.
Preprocessing = turning messy raw data into model-ready data.

Steps we do here:
  1. Drop columns we don't need
  2. Handle '?' (unknown) values — replace with most common value
  3. Encode text → numbers  (e.g. 'yes'→1, 'no'→0)
  4. Return clean X (features) and y (target/label)
"""

import pandas as pd
import numpy as np


def load_and_clean(filepath: str):
    """
    Loads CSV, cleans it, and returns features (X) and labels (y).

    Parameters:
        filepath (str): Path to the CSV file

    Returns:
        X (DataFrame): Feature columns — what the model learns FROM
        y (Series):    Target column  — what the model is trying to PREDICT
    """

    # ── Step 1: Load data ──────────────────────────────────────────────────
    # pd.read_csv reads a CSV file into a DataFrame (like an Excel sheet)
    df = pd.read_csv(filepath)
    print(f"[INFO] Loaded data: {df.shape[0]} rows, {df.shape[1]} columns")

    # ── Step 2: Drop useless columns ──────────────────────────────────────
    # 'ID'       → just a row number, gives no useful info
    # 'age_desc' → always "18 and more", zero variation = zero info
    # 'result'   → this is literally just A1–A10 summed, so it would
    #              "leak" the answer to the model (data leakage!)
    # 'contry_of_res' → too many unique values, not predictive here
    cols_to_drop = ['ID', 'age_desc', 'result', 'contry_of_res']
    df.drop(columns=cols_to_drop, inplace=True)
    print(f"[INFO] Dropped columns: {cols_to_drop}")

    # ── Step 3: Handle '?' values ─────────────────────────────────────────
    # '?' means "unknown" in this dataset
    # Strategy: replace with the MODE (most frequent value) of that column
    # This is called "mode imputation" — a simple but effective technique
    for col in df.columns:
        if df[col].dtype == object:                      # only text columns
            mask = df[col] == '?'
            if mask.sum() > 0:
                mode_val = df.loc[~mask, col].mode()[0]  # most common value
                df.loc[mask, col] = mode_val
                print(f"[INFO] Replaced {mask.sum()} '?' in '{col}' with '{mode_val}'")

    # ── Step 4: Encode binary text columns → 0 / 1 ───────────────────────
    # ML models only understand numbers, not words
    # 'yes'/'no' → 1/0    |    'f'/'m' → 0/1    etc.
    binary_map = {
        'gender':          {'f': 0, 'm': 1},
        'jaundice':        {'no': 0, 'yes': 1},
        'austim':          {'no': 0, 'yes': 1},   # family history of autism
        'used_app_before': {'no': 0, 'yes': 1},
    }
    for col, mapping in binary_map.items():
        df[col] = df[col].map(mapping)
    print("[INFO] Binary columns encoded")

    # ── Step 5: One-Hot Encode multi-category columns ─────────────────────
    # Some columns have MORE than 2 categories (e.g. ethnicity, relation)
    # We can't just say Asian=1, Hispanic=2 — that implies an order!
    # One-Hot Encoding creates a separate 0/1 column for each category
    #
    # Example:
    #   relation='Self'   → Self=1, Parent=0, Relative=0, ...
    #   relation='Parent' → Self=0, Parent=1, Relative=0, ...
    #
    # drop_first=True removes one column to avoid redundancy
    df = pd.get_dummies(df, columns=['ethnicity', 'relation'], drop_first=True)
    print("[INFO] One-hot encoded: ethnicity, relation")

    # ── Step 6: Separate features and target ──────────────────────────────
    # X = everything the model uses to make a prediction (input)
    # y = the answer we want to predict (output)
    # 'Class/ASD': 1 = has ASD, 0 = does not have ASD
    X = df.drop(columns=['Class/ASD'])
    y = df['Class/ASD']

    print(f"[INFO] Final feature shape: {X.shape}")
    print(f"[INFO] Target distribution: {dict(y.value_counts())}")

    return X, y


def get_feature_names(filepath: str):
    """Helper to get feature names without returning full data."""
    X, _ = load_and_clean(filepath)
    return X.columns.tolist()
