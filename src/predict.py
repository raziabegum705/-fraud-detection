"""
src/predict.py
Loads model + scaler and predicts fraud for a single transaction dict.
"""

import os, sys, pickle
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from preprocess import engineer_features, FEATURES

MODEL_PATH  = "models/fraud_model.pkl"
SCALER_PATH = "models/scaler.pkl"


def load_artifacts():
    with open(MODEL_PATH,  "rb") as f: model  = pickle.load(f)
    with open(SCALER_PATH, "rb") as f: scaler = pickle.load(f)
    return model, scaler


def predict_transaction(txn: dict, model=None, scaler=None) -> dict:
    if model is None or scaler is None:
        model, scaler = load_artifacts()

    df  = pd.DataFrame([txn])
    df  = engineer_features(df)
    X   = df[FEATURES]
    Xsc = scaler.transform(X)

    label = model.predict(Xsc)[0]
    proba = model.predict_proba(Xsc)[0][1]

    risk = "HIGH" if proba > 0.7 else "MEDIUM" if proba > 0.4 else "LOW"
    return {
        "fraud":       bool(label),
        "probability": round(float(proba) * 100, 2),
        "risk_level":  risk,
    }


if __name__ == "__main__":
    model, scaler = load_artifacts()
    samples = [
        dict(amount=45.0, hour=14, age=34, n_transactions_1h=1,
             distance_from_home=5.2, is_foreign=0, is_online=0, merchant_risk=0.1),
        dict(amount=1850.0, hour=2, age=29, n_transactions_1h=12,
             distance_from_home=320.0, is_foreign=1, is_online=1, merchant_risk=0.92),
    ]
    for s in samples:
        r = predict_transaction(s, model, scaler)
        flag = "🚨 FRAUD" if r["fraud"] else "✅ LEGIT"
        print(f"{flag}  |  Prob: {r['probability']}%  |  Risk: {r['risk_level']}")
