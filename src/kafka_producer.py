import json
import pandas as pd
import random
import time
from kafka import KafkaProducer

# Kafka Producer
producer = KafkaProducer(
    bootstrap_servers="localhost:9092",
    value_serializer=lambda v: json.dumps(v).encode("utf-8"),
    linger_ms=5
)

# Load dataset
df = pd.read_csv("data/creditcard.csv")

X = df.drop("Class", axis=1)
y = df["Class"]

print("\n🚀 Kafka Producer Started")
print("Streaming transactions...\n")

count = 0

try:

    while True:

        idx = random.randint(0, len(X) - 1)

        message = {
            "transaction_id": int(idx),
            "features": X.iloc[idx].tolist(),
            "actual_label": int(y.iloc[idx])
        }

        future = producer.send("transactions", message)

        # ensure message delivered
        record_metadata = future.get(timeout=10)

        count += 1

        print(
            f"[Producer] Txn Sent #{count} | "
            f"Partition {record_metadata.partition} | "
            f"Offset {record_metadata.offset}"
        )

        time.sleep(0.1)

except KeyboardInterrupt:

    print("\nStopping producer...")
    producer.flush()
    producer.close()