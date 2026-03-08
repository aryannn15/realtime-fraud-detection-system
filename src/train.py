# src/train.py

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_auc_score,
    average_precision_score
)

# 1. Load Data
df = pd.read_csv("data/creditcard.csv")

# 2. Split Features & Target
X = df.drop("Class", axis=1)
y = df["Class"]

# 3. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# 4. Handle class imbalance
scale_pos_weight = len(y_train[y_train == 0]) / len(y_train[y_train == 1])
print("scale_pos_weight:", scale_pos_weight)

# 5. Train Model
model = XGBClassifier(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.1,
    scale_pos_weight=scale_pos_weight,
    eval_metric="logloss"
)

model.fit(X_train, y_train)

# 6. Get Probabilities
y_proba = model.predict_proba(X_test)[:, 1]

# 7. Apply Threshold
THRESHOLD = 0.8
y_pred = (y_proba >= THRESHOLD).astype(int)

# 8. Evaluation
print("Threshold used:", THRESHOLD)
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_proba))
print("PR-AUC:", average_precision_score(y_test, y_proba))

# 9. Save Model + Threshold
joblib.dump(model, "models/fraud_model.pkl")
joblib.dump(THRESHOLD, "models/threshold.pkl")

print("Model and threshold saved successfully.")