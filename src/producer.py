import json
import time
import argparse
from kafka import KafkaProducer

from src.config import KAFKA_BOOTSTRAP_SERVERS, KAFKA_TRANSACTIONS_TOPIC
from src.data_generator import generate_transaction


def run_producer(interval: float = 1.0, count: int = 0):
    print(f"Connecting Kafka Producer to {KAFKA_BOOTSTRAP_SERVERS}...")
    producer = KafkaProducer(
        bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
        api_version=(2, 8, 1),
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
    )
    print(f"Streaming transactions to topic '{KAFKA_TRANSACTIONS_TOPIC}'...")

    sent = 0
    try:
        while count == 0 or sent < count:
            tx = generate_transaction(is_fraud=(sent % 3 == 0))
            # Drop ground truth label before sending to stream (keep separately only for logging)
            actual_label = tx.pop("is_fraud", None)
            producer.send(KAFKA_TRANSACTIONS_TOPIC, value=tx)
            sent += 1
            print(
                f"[PRODUCER] Sent #{sent} | {tx['transaction_id']} | "
                f"${tx['amount']:.2f} | {tx['merchant_category']} | actual_fraud={actual_label}"
            )
            time.sleep(interval)
    except KeyboardInterrupt:
        print("Stopping producer...")
    finally:
        producer.flush()
        producer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Kafka Transaction Stream Producer")
    parser.add_argument("--interval", type=float, default=1.0, help="Seconds between messages")
    parser.add_argument("--count", type=int, default=0, help="Number of messages (0 = infinite)")
    args = parser.parse_args()
    run_producer(interval=args.interval, count=args.count)
