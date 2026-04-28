"""
src/preprocess.py
Cleans and engineers features for the fraud detection model.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler


FEATURES = [
    "amount", "hour", "age", "n_transactions_1h",
    "distance_from_home", "is_foreign", "is_online", "merchant_risk",
    "amount_log", "high_risk_hour",
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["amount_log"]     = np.log1p(df["amount"])
    df["high_risk_hour"] = df["hour"].apply(lambda h: 1 if h < 5 or h > 22 else 0)
    return df


def get_X_y(df: pd.DataFrame):
    df = engineer_features(df)
    X = df[FEATURES]
    y = df["class"]
    return X, y


def scale(X_train, X_test):
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)
    return X_train_sc, X_test_sc, scaler
