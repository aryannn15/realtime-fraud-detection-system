# src/api.py

from fastapi import FastAPI
from pydantic import BaseModel
from src.predict_utils import predict_transaction

app = FastAPI()


class Transaction(BaseModel):
    features: list


@app.post("/predict")
def predict(transaction: Transaction):

    probability, prediction = predict_transaction(transaction.features)

    return {
        "fraud_probability": float(probability),
        "prediction": prediction
    }