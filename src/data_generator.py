import random
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, Any, List


MERCHANT_CATEGORIES = [
    "grocery", "gas_station", "restaurant", "retail", "pharmacy",
    "electronics", "travel", "crypto_exchange", "luxury_goods", "wire_transfer"
]
HIGH_RISK_CATEGORIES = {"crypto_exchange", "luxury_goods", "wire_transfer", "electronics"}
COUNTRIES = ["US", "IN", "UK", "CA", "DE", "NG", "RU", "BR", "SG"]


def generate_transaction(is_fraud: bool = None, base_time: datetime = None) -> Dict[str, Any]:
    """Generate a single realistic payment transaction."""
    if is_fraud is None:
        is_fraud = random.random() < 0.05  # 5% fraud rate

    if base_time is None:
        base_time = datetime.utcnow()

    tx_time = base_time - timedelta(minutes=random.randint(0, 60))
    hour = tx_time.hour
    dow = tx_time.weekday()

    if is_fraud:
        amount = round(float(np.random.lognormal(mean=6.5, sigma=0.8)), 2)  # High amounts
        distance_from_home = round(float(np.random.exponential(scale=180.0)), 2)
        distance_from_last_tx = round(float(np.random.exponential(scale=120.0)), 2)
        ratio_to_median = round(float(np.random.uniform(2.5, 12.0)), 2)
        tx_count_last_1h = int(np.random.randint(4, 15))
        merchant_category = random.choice(list(HIGH_RISK_CATEGORIES))
        country = random.choice(["NG", "RU", "BR", "US", "UK"])
        is_foreign_country = 1 if random.random() < 0.75 else 0
        card_present = 1 if random.random() < 0.15 else 0
        if random.random() < 0.7:
            hour = random.choice([0, 1, 2, 3, 4, 23])
    else:
        amount = round(float(np.random.lognormal(mean=3.5, sigma=0.9)), 2)  # Normal amounts
        distance_from_home = round(float(np.random.exponential(scale=12.0)), 2)
        distance_from_last_tx = round(float(np.random.exponential(scale=5.0)), 2)
        ratio_to_median = round(float(np.random.uniform(0.2, 2.2)), 2)
        tx_count_last_1h = int(np.random.randint(0, 4))
        merchant_category = random.choice(MERCHANT_CATEGORIES[:6])
        country = random.choice(["US", "IN", "UK", "CA"])
        is_foreign_country = 1 if random.random() < 0.08 else 0
        card_present = 1 if random.random() < 0.75 else 0

    return {
        "transaction_id": f"TX-{random.randint(100000, 999999)}",
        "user_id": f"USR-{random.randint(1000, 1999)}",
        "timestamp": tx_time.replace(hour=hour).isoformat() + "Z",
        "amount": max(1.0, min(amount, 25000.0)),
        "hour_of_day": hour,
        "day_of_week": dow,
        "distance_from_home_km": distance_from_home,
        "distance_from_last_tx_km": distance_from_last_tx,
        "ratio_to_median_purchase_price": ratio_to_median,
        "tx_count_last_1h": tx_count_last_1h,
        "merchant_category": merchant_category,
        "country": country,
        "is_foreign_country": is_foreign_country,
        "card_present": card_present,
        "is_fraud": int(is_fraud),
    }


def generate_dataset(n_samples: int = 5000, fraud_ratio: float = 0.08, seed: int = 42) -> pd.DataFrame:
    """Generate a synthetic tabular dataset for training/evaluation."""
    random.seed(seed)
    np.random.seed(seed)
    records: List[Dict[str, Any]] = []
    for _ in range(n_samples):
        is_fraud = random.random() < fraud_ratio
        records.append(generate_transaction(is_fraud=is_fraud))
    return pd.DataFrame(records)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Transform raw transaction DataFrame into model-ready feature matrix."""
    out = df.copy()
    out["amount_log"] = np.log1p(out["amount"].clip(lower=0))
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
    out["is_night"] = out["hour_of_day"].isin([0, 1, 2, 3, 4, 22, 23]).astype(int)
    out["is_high_risk_merchant"] = out["merchant_category"].isin(HIGH_RISK_CATEGORIES).astype(int)
    return out
