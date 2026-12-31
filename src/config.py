import os

# Kafka Settings
KAFKA_BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
KAFKA_TRANSACTIONS_TOPIC = os.getenv("KAFKA_TRANSACTIONS_TOPIC", "transactions")
KAFKA_ALERTS_TOPIC = os.getenv("KAFKA_ALERTS_TOPIC", "fraud_alerts")
KAFKA_GROUP_ID = os.getenv("KAFKA_GROUP_ID", "fraud-detector-group")

# MLflow Settings
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns")
MLFLOW_EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "fraud_detection_xgboost")

# Model & Artifact Paths
ARTIFACTS_DIR = os.getenv("ARTIFACTS_DIR", "./artifacts")
MODEL_PATH = os.path.join(ARTIFACTS_DIR, "fraud_xgboost_model.joblib")
METADATA_PATH = os.path.join(ARTIFACTS_DIR, "model_metadata.json")

# Thresholds
FRAUD_THRESHOLD = float(os.getenv("FRAUD_THRESHOLD", "0.50"))
HIGH_RISK_THRESHOLD = float(os.getenv("HIGH_RISK_THRESHOLD", "0.80"))

# Feature Columns (exact order used during training & inference)
FEATURE_COLUMNS = [
    "amount",
    "amount_log",
    "hour_of_day",
    "day_of_week",
    "is_weekend",
    "is_night",
    "distance_from_home_km",
    "distance_from_last_tx_km",
    "ratio_to_median_purchase_price",
    "tx_count_last_1h",
    "is_foreign_country",
    "is_high_risk_merchant",
    "card_present",
]
