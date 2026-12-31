"""
Quick standalone test script (no Kafka required).
Run after starting the FastAPI server or directly import TestClient.
"""
import json
from fastapi.testclient import TestClient
from src.api import app


def run_tests():
    with TestClient(app) as client:
        print("--- 1. Health Check ---")
        r = client.get("/health")
        print(r.status_code, r.json())
        assert r.status_code == 200

        print("\n--- 2. Model Info ---")
        r = client.get("/model-info")
        print(r.status_code, json.dumps(r.json(), indent=2))
        assert r.status_code == 200

        print("\n--- 3. Predict: Likely Legitimate Transaction ---")
        legit_tx = {
            "transaction_id": "TX-LEGIT-001",
            "user_id": "USR-1001",
            "amount": 42.50,
            "hour_of_day": 14,
            "day_of_week": 2,
            "distance_from_home_km": 3.2,
            "distance_from_last_tx_km": 1.1,
            "ratio_to_median_purchase_price": 0.9,
            "tx_count_last_1h": 1,
            "merchant_category": "grocery",
            "country": "IN",
            "is_foreign_country": 0,
            "card_present": 1,
        }
        r = client.post("/predict", json=legit_tx)
        print(r.status_code, json.dumps(r.json(), indent=2))
        assert r.status_code == 200

        print("\n--- 4. Predict: Likely Fraudulent Transaction ---")
        fraud_tx = {
            "transaction_id": "TX-FRAUD-999",
            "user_id": "USR-1042",
            "amount": 4850.00,
            "hour_of_day": 2,
            "day_of_week": 6,
            "distance_from_home_km": 320.5,
            "distance_from_last_tx_km": 210.0,
            "ratio_to_median_purchase_price": 9.4,
            "tx_count_last_1h": 11,
            "merchant_category": "crypto_exchange",
            "country": "NG",
            "is_foreign_country": 1,
            "card_present": 0,
        }
        r = client.post("/predict", json=fraud_tx)
        print(r.status_code, json.dumps(r.json(), indent=2))
        assert r.status_code == 200
        assert r.json()["is_fraud"] is True

        print("\nAll local API tests passed!")


if __name__ == "__main__":
    run_tests()
