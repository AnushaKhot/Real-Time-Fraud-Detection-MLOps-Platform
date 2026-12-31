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

## Key Engineering Highlights

* **Low-Latency Scoring (~10–20ms):** FastAPI loads the trained XGBoost model and SHAP `TreeExplainer` once at startup so incoming transactions are scored without reloading artifacts per request.
* **Explainable AI (SHAP):** Instead of returning a black-box score, `/predict` computes per-transaction SHAP values and returns the top 5 risk factors (`increases_risk` / `decreases_risk`) so analysts can see *why* a payment was flagged.
* **Decoupled Streaming Architecture:** Apache Kafka separates transaction ingestion (`transactions`), real-time scoring (`consumer.py` → FastAPI), and alerting (`fraud_alerts`), mirroring how production payment pipelines handle spikes.
* **Experiment Tracking (MLflow):** Training runs automatically log hyperparameters, evaluation metrics (`roc_auc`, `pr_auc`, `precision`, `recall`, `f1_score`), and serialized model artifacts for reproducibility.

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Model & Explainability** | XGBoost, SHAP, Scikit-learn, Pandas |
| **API Serving** | FastAPI, Uvicorn, Pydantic |
| **Streaming** | Apache Kafka (`kafka-python-ng`), Zookeeper |
| **MLOps & Tracking** | MLflow |
| **Containerization** | Docker, Docker Compose |

## Future Improvements

* Add realistic overlapping edge cases to `src/data_generator.py` (since clean synthetic data currently yields `1.0` metrics).
* Persist flagged transactions and SHAP explanations into PostgreSQL for analyst dashboards.
* Add automated CI/CD checks (GitHub Actions) to run `pytest` on every push.
