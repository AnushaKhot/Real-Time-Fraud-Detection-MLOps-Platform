import json
import os
import requests
from kafka import KafkaConsumer, KafkaProducer

from src.config import (
    KAFKA_BOOTSTRAP_SERVERS,
    KAFKA_TRANSACTIONS_TOPIC,
    KAFKA_ALERTS_TOPIC,
    KAFKA_GROUP_ID,
)

FASTAPI_URL = os.getenv("FASTAPI_URL", "http://localhost:8000/predict")


def run_consumer():
    print(f"Connecting Kafka Consumer to {KAFKA_BOOTSTRAP_SERVERS}...")
    consumer = KafkaConsumer(
        KAFKA_TRANSACTIONS_TOPIC,
        bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
        group_id=KAFKA_GROUP_ID,
        auto_offset_reset="latest",
        value_deserializer=lambda m: json.loads(m.decode("utf-8")),
    )
    alert_producer = KafkaProducer(
        bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
    )

    print(f"Listening on '{KAFKA_TRANSACTIONS_TOPIC}' -> scoring via {FASTAPI_URL}...")
    try:
        for message in consumer:
            tx = message.value
            try:
                resp = requests.post(FASTAPI_URL, json=tx, timeout=5)
                resp.raise_for_status()
                result = resp.json()

                status = "🚨 FRAUD ALERT" if result["is_fraud"] else "✅ LEGIT"
                print(
                    f"[CONSUMER] {status} | {result['transaction_id']} | "
                    f"prob={result['fraud_probability']:.4f} | "
                    f"risk={result['risk_level']} | latency={result['latency_ms']}ms"
                )

                if result["is_fraud"]:
                    alert_producer.send(KAFKA_ALERTS_TOPIC, value=result)
                    alert_producer.flush()
                    top_factor = result["top_risk_factors"][0] if result["top_risk_factors"] else {}
                    print(
                        f"   ↳ Published to '{KAFKA_ALERTS_TOPIC}' | "
                        f"Top SHAP factor: {top_factor.get('feature')} ({top_factor.get('shap_value')})"
                    )
            except Exception as e:
                print(f"[CONSUMER ERROR] Failed to score {tx.get('transaction_id')}: {e}")
    except KeyboardInterrupt:
        print("Stopping consumer...")
    finally:
        consumer.close()
        alert_producer.close()


if __name__ == "__main__":
    run_consumer()
