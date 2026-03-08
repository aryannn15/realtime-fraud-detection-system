import json
import joblib
import csv
import os
from datetime import datetime
from kafka import KafkaConsumer

# -------------------------------
# Project Paths (robust handling)
# -------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

LOG_DIR = os.path.join(BASE_DIR, "logs")
os.makedirs(LOG_DIR, exist_ok=True)

prediction_log = os.path.join(LOG_DIR, "prediction_logs.csv")
alert_log = os.path.join(LOG_DIR, "fraud_alerts.csv")

model_path = os.path.join(BASE_DIR, "models", "fraud_model.pkl")
threshold_path = os.path.join(BASE_DIR, "models", "threshold.pkl")


# -------------------------------
# Load ML Model
# -------------------------------

model = joblib.load(model_path)
threshold = joblib.load(threshold_path)


# -------------------------------
# Kafka Consumer
# -------------------------------

consumer = KafkaConsumer(
    "transactions",
    bootstrap_servers="localhost:9092",
    group_id="fraud-detection-group",
    auto_offset_reset="earliest",
    enable_auto_commit=True,
    value_deserializer=lambda x: json.loads(x.decode("utf-8"))
)

print("\n🧠 Fraud Detection Consumer Started\n")


# -------------------------------
# Create CSV headers if needed
# -------------------------------

if not os.path.exists(prediction_log):
    with open(prediction_log, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "transaction_id",
            "actual_label",
            "probability",
            "prediction",
            "kafka_offset",
            "timestamp"
        ])

if not os.path.exists(alert_log):
    with open(alert_log, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "transaction_id",
            "probability",
            "actual_label",
            "kafka_offset",
            "timestamp"
        ])


# -------------------------------
# Streaming Loop
# -------------------------------

processed = 0
fraud_count = 0

for message in consumer:

    data = message.value

    transaction_id = data["transaction_id"]
    features = data["features"]
    actual = data["actual_label"]

    probability = model.predict_proba([features])[0][1]
    prediction = int(probability >= threshold)

    processed += 1

    if prediction == 1:
        fraud_count += 1

    print(
        f"[Consumer] Txn {transaction_id} | "
        f"Prob {probability:.4f} | "
        f"Pred {prediction} | "
        f"Offset {message.offset}"
    )

    # -------------------------------
    # Log prediction
    # -------------------------------

    with open(prediction_log, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            transaction_id,
            actual,
            probability,
            prediction,
            message.offset,
            datetime.utcnow()
        ])

    # -------------------------------
    # Fraud Alert Logging
    # -------------------------------

    if prediction == 1:

        print("⚠ FRAUD ALERT DETECTED")

        with open(alert_log, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                transaction_id,
                probability,
                actual,
                message.offset,
                datetime.utcnow()
            ])

    # -------------------------------
    # Stream Statistics
    # -------------------------------

    if processed % 100 == 0:

        fraud_rate = fraud_count / processed

        print("\n------ STREAM STATS ------")
        print("Transactions processed:", processed)
        print("Fraud detected:", fraud_count)
        print("Fraud rate:", round(fraud_rate, 5))
        print("--------------------------\n")