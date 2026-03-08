import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

logs = pd.read_csv("logs/prediction_logs.csv")

y_true = logs["actual_label"]
y_pred = logs["prediction"]

print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_pred))

print("\nClassification Report:")
print(classification_report(y_true, y_pred))

fraud_rate = logs["prediction"].mean()

print("\nPredicted Fraud Rate:", fraud_rate)