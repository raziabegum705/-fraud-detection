"""
src/train_model.py
Trains a Random Forest fraud detector with SMOTE oversampling.
Saves model + scaler to models/
Run: python src/train_model.py
"""

import os, sys, pickle
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, average_precision_score)

sys.path.insert(0, os.path.dirname(__file__))
from preprocess import get_X_y, scale

DATA_PATH  = "data/transactions.csv"
MODEL_DIR  = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "fraud_model.pkl")
SCALER_PATH= os.path.join(MODEL_DIR, "scaler.pkl")


def train():
    print("Loading data …")
    df = pd.read_csv(DATA_PATH)

    X, y = get_X_y(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    X_train_sc, X_test_sc, scaler = scale(X_train, X_test)

    # SMOTE – handle class imbalance
    try:
        from imblearn.over_sampling import SMOTE
        sm = SMOTE(random_state=42)
        X_train_sc, y_train = sm.fit_resample(X_train_sc, y_train)
        print("SMOTE applied ✅")
    except ImportError:
        print("imbalanced-learn not installed – skipping SMOTE")

    print("Training Random Forest …")
    model = RandomForestClassifier(
        n_estimators=200, max_depth=12,
        class_weight="balanced", random_state=42, n_jobs=-1)
    model.fit(X_train_sc, y_train)

    y_pred  = model.predict(X_test_sc)
    y_proba = model.predict_proba(X_test_sc)[:, 1]

    print(f"\n{'='*50}")
    print(f"  ROC-AUC  : {roc_auc_score(y_test, y_proba):.4f}")
    print(f"  Avg Prec : {average_precision_score(y_test, y_proba):.4f}")
    print(f"{'='*50}")
    print(classification_report(y_test, y_pred,
                                target_names=["Legitimate", "Fraud"]))

    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(MODEL_PATH,  "wb") as f: pickle.dump(model, f)
    with open(SCALER_PATH, "wb") as f: pickle.dump(scaler, f)
    print(f"Model  saved → {MODEL_PATH}")
    print(f"Scaler saved → {SCALER_PATH}")


if __name__ == "__main__":
    train()
