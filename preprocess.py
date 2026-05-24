"""
preprocess.py
-------------
Handles all data cleaning, feature engineering, and scaling.
Returns train/test splits ready for model training.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import os


def load_and_preprocess(filepath="data/credit_data.csv"):
    """
    Load raw CSV, clean it, engineer features, scale, and split.
    Returns: X_train, X_test, y_train, y_test, feature_names
    """
    df = pd.read_csv(filepath)

    # ── 1. Handle Missing Values ─────────────────────────────────
    # Fill numeric columns with their median (robust to outliers)
    for col in df.select_dtypes(include=[np.number]).columns:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())

    # ── 2. Feature Engineering ───────────────────────────────────
    # Loan-to-income ratio: how heavy is the loan relative to income?
    df["loan_to_income"] = (df["loan_amount"] / df["income"]).round(4)

    # Recompute debt_to_income in case it was missing
    if "debt_to_income" not in df.columns:
        df["debt_to_income"] = (df["existing_debts"] / df["income"]).round(4)

    # ── 3. Define Feature Matrix & Target ────────────────────────
    feature_cols = [
        "age",
        "income",
        "loan_amount",
        "existing_debts",
        "credit_history",
        "payment_history",
        "credit_utilization",
        "debt_to_income",
        "loan_to_income",
    ]

    X = df[feature_cols].copy()
    y = df["credit_risk"].copy()

    # ── 4. Train / Test Split (80 / 20) ─────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # ── 5. Feature Scaling ───────────────────────────────────────
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    # Save scaler so the app can use it at prediction time
    os.makedirs("models", exist_ok=True)
    joblib.dump(scaler, "models/scaler.pkl")
    joblib.dump(feature_cols, "models/feature_cols.pkl")

    return X_train_scaled, X_test_scaled, y_train, y_test, feature_cols, df
