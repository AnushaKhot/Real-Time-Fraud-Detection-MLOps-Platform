# Real-Time Fraud Detection & MLOps Platform

End-to-end real-time payment fraud detection platform built with **Python, XGBoost, SHAP, MLflow, Apache Kafka, FastAPI, and Docker**.

## Architecture

```
Transaction Producer (Kafka)
        │
        ▼
  Kafka Topic: `transactions`
        │
        ▼
Kafka Consumer ──POST /predict──► FastAPI Scoring Service (XGBoost + SHAP)
        │                                     │
        ▼ (if fraud)                   MLflow Tracking
Kafka Topic: `fraud_alerts`            (Metrics & Model Artifacts)
```

## Project Structure

```
realtime-fraud-detection-mlops/
├── src/
│   ├── config.py          # Environment & feature configuration
│   ├── data_generator.py  # Synthetic transaction generator & feature engineering
│   ├── train.py           # XGBoost training + MLflow experiment logging
│   ├── explainer.py       # SHAP TreeExplainer for per-transaction risk factors
│   ├── api.py             # FastAPI service (/health, /model-info, /predict)
│   ├── producer.py        # Kafka transaction stream producer
│   └── consumer.py        # Kafka consumer scoring via FastAPI & emitting alerts
├── tests/
│   └── test_api_local.py  # Standalone API verification script (no Kafka needed)
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## Quick Start 1: Local Testing (No Docker / Kafka Required)

```bash
# 1. Create virtual environment & install dependencies
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 2. Train XGBoost model & log experiment to MLflow
python -m src.train

# 3. Run standalone API test (tests /health, /model-info, legit & fraud /predict)
python -m tests.test_api_local

# 4. (Optional) Start FastAPI server & open Swagger UI at http://localhost:8000/docs
uvicorn src.api:app --reload

# 5. (Optional) Launch MLflow UI at http://localhost:5000
mlflow ui --backend-store-uri file:./mlruns
```

## Quick Start 2: Full Stack with Docker Compose (Kafka + MLflow + FastAPI)

```bash
# 1. Build and start all services (Zookeeper, Kafka, MLflow, FastAPI, Consumer)
docker compose up --build

# 2. In a second terminal, stream live transactions into Kafka
python -m src.producer --interval 1.0 --count 25
```

- **Swagger UI:** `http://localhost:8000/docs`
- **MLflow UI:** `http://localhost:5000`
