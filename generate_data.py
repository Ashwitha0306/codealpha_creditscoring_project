"""
generate_data.py
----------------
Generates a realistic synthetic credit scoring dataset.
Saves it to data/credit_data.csv
"""

import numpy as np
import pandas as pd

np.random.seed(42)
n = 2000

age = np.random.randint(22, 65, n)
income = np.random.normal(55000, 20000, n).clip(15000, 200000).astype(int)
loan_amount = np.random.normal(15000, 8000, n).clip(1000, 60000).astype(int)
existing_debts = np.random.normal(8000, 5000, n).clip(0, 40000).astype(int)

# credit_history: 0 = Poor, 1 = Fair, 2 = Good
credit_history = np.random.choice([0, 1, 2], n, p=[0.2, 0.35, 0.45])

# payment_history: 0 = Poor, 1 = Fair, 2 = Good
payment_history = np.random.choice([0, 1, 2], n, p=[0.15, 0.30, 0.55])

credit_limit = (income * np.random.uniform(0.3, 0.8, n)).astype(int)
credit_used = (credit_limit * np.random.uniform(0.1, 1.0, n)).astype(int)
credit_utilization = (credit_used / credit_limit).clip(0, 1)

# Engineered features
debt_to_income = existing_debts / income

# Build credit score (internal logic for label generation)
score = (
    0.30 * (credit_history / 2) +
    0.25 * (payment_history / 2) +
    0.20 * (1 - credit_utilization) +
    0.15 * (1 - debt_to_income.clip(0, 1)) +
    0.10 * ((income - 15000) / (200000 - 15000))
)

noise = np.random.normal(0, 0.05, n)
score = (score + noise).clip(0, 1)

# 1 = Good Credit Risk, 0 = Bad Credit Risk
credit_risk = (score > 0.50).astype(int)

df = pd.DataFrame({
    "age": age,
    "income": income,
    "loan_amount": loan_amount,
    "existing_debts": existing_debts,
    "credit_history": credit_history,       # 0=Poor, 1=Fair, 2=Good
    "payment_history": payment_history,     # 0=Poor, 1=Fair, 2=Good
    "credit_utilization": credit_utilization.round(4),
    "debt_to_income": debt_to_income.round(4),
    "credit_risk": credit_risk              # 1=Good, 0=Bad
})

# Introduce a few missing values for realism
for col in ["income", "loan_amount", "credit_utilization"]:
    idx = np.random.choice(df.index, size=30, replace=False)
    df.loc[idx, col] = np.nan

df.to_csv("data/credit_data.csv", index=False)
print(f"Dataset saved: {len(df)} rows, {df.shape[1]} columns")
print(df["credit_risk"].value_counts())
