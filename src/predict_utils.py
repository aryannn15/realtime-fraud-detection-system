# src/predict_utils.py

import joblib
import numpy as np

# Load model and threshold once
model = joblib.load("models/fraud_model.pkl")
threshold = joblib.load("models/threshold.pkl")


def predict_transaction(features):
    data = np.array(features).reshape(1, -1)

    probability = model.predict_proba(data)[0][1]

    prediction = int(probability >= threshold)

    return probability, prediction