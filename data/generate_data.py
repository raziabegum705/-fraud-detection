"""
data/generate_data.py
Generates a synthetic credit card transaction dataset (5000 rows).
~5% fraudulent transactions to simulate real-world class imbalance.
Run: python data/generate_data.py
"""

import pandas as pd
import numpy as np

np.random.seed(42)
N = 5000
FRAUD_RATE = 0.05
n_fraud = int(N * FRAUD_RATE)
n_legit = N - n_fraud

def make_legit(n):
    return pd.DataFrame({
        "amount":        np.random.exponential(scale=85, size=n).round(2),
        "hour":          np.random.randint(6, 23, size=n),
        "age":           np.random.randint(22, 70, size=n),
        "n_transactions_1h": np.random.poisson(2, size=n),
        "distance_from_home": np.random.exponential(10, size=n).round(1),
        "is_foreign":    np.random.choice([0, 1], size=n, p=[0.95, 0.05]),
        "is_online":     np.random.choice([0, 1], size=n, p=[0.60, 0.40]),
        "merchant_risk": np.random.uniform(0.0, 0.3, size=n).round(3),
        "class":         0,
    })

def make_fraud(n):
    return pd.DataFrame({
        "amount":        np.random.exponential(scale=400, size=n).round(2),
        "hour":          np.random.choice(list(range(0, 5)) + list(range(22, 24)), size=n),
        "age":           np.random.randint(18, 75, size=n),
        "n_transactions_1h": np.random.poisson(8, size=n),
        "distance_from_home": np.random.exponential(150, size=n).round(1),
        "is_foreign":    np.random.choice([0, 1], size=n, p=[0.30, 0.70]),
        "is_online":     np.random.choice([0, 1], size=n, p=[0.20, 0.80]),
        "merchant_risk": np.random.uniform(0.6, 1.0, size=n).round(3),
        "class":         1,
    })

df = pd.concat([make_legit(n_legit), make_fraud(n_fraud)], ignore_index=True)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
df.to_csv("data/transactions.csv", index=False)
print(f"Dataset saved: {len(df)} rows")
print(df["class"].value_counts().rename({0: "Legitimate", 1: "Fraud"}))
