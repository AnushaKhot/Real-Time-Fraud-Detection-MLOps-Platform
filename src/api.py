import json
import os
import time
import joblib
import pandas as pd
from contextlib import asynccontextmanager
from typing import List, Optional, Dict, Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import (
    MODEL_PATH,
    METADATA_PATH,
    FEATURE_COLUMNS,
    FRAUD_THRESHOLD,
    HIGH_RISK_THRESHOLD,
)
from src.data_generator import engineer_features
from src.explainer import FraudExplainer


model_bundle: Dict[str, Any] = {
    "model": None,
    "explainer": None,
    "metadata": {},
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
        model_bundle["model"] = model
        model_bundle["explainer"] = FraudExplainer(model, FEATURE_COLUMNS)
        if os.path.exists(METADATA_PATH):
            with open(METADATA_PATH, "r") as f:
                model_bundle["metadata"] = json.load(f)
        print(f"Loaded XGBoost model & SHAP explainer from {MODEL_PATH}")
    else:
        print(f"WARNING: Model not found at {MODEL_PATH}. Run `python -m src.train` first.")
    yield


app = FastAPI(
    title="Real-Time Fraud Detection & MLOps API",
    description="XGBoost + SHAP real-time transaction scoring API integrated with MLflow & Kafka.",
    version="1.0.0",
    lifespan=lifespan,
)


class TransactionRequest(BaseModel):
    transaction_id: str = Field(..., example="TX-901234")
    user_id: str = Field(..., example="USR-1042")
    amount: float = Field(..., gt=0, example=2450.50)
    hour_of_day: int = Field(..., ge=0, le=23, example=2)
    day_of_week: int = Field(..., ge=0, le=6, example=6)
    distance_from_home_km: float = Field(..., ge=0, example=215.4)
    distance_from_last_tx_km: float = Field(..., ge=0, example=140.2)
    ratio_to_median_purchase_price: float = Field(..., gt=0, example=7.8)
    tx_count_last_1h: int = Field(..., ge=0, example=9)
    merchant_category: str = Field(..., example="crypto_exchange")
    country: str = Field(..., example="NG")
    is_foreign_country: int = Field(..., ge=0, le=1, example=1)
    card_present: int = Field(..., ge=0, le=1, example=0)


class ShapFactor(BaseModel):
    feature: str
    value: float
    shap_value: float
    impact: str


class PredictionResponse(BaseModel):
    transaction_id: str
    user_id: str
    fraud_probability: float
    is_fraud: bool
    risk_level: str
    latency_ms: float
    top_risk_factors: List[ShapFactor]
    model_run_id: Optional[str] = None


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": model_bundle["model"] is not None,
        "threshold": FRAUD_THRESHOLD,
    }


@app.get("/model-info")
def model_info():
    if not model_bundle["metadata"]:
        raise HTTPException(status_code=503, detail="Model metadata not available. Train the model first.")
    return model_bundle["metadata"]


@app.post("/predict", response_model=PredictionResponse)
def predict_fraud(tx: TransactionRequest):
    if model_bundle["model"] is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Run `python -m src.train` and restart the server.",
        )

    start_time = time.perf_counter()

    raw_df = pd.DataFrame([tx.model_dump()])
    features_df = engineer_features(raw_df)
    X = features_df[FEATURE_COLUMNS]

    prob = float(model_bundle["model"].predict_proba(X)[0, 1])
    is_fraud = prob >= FRAUD_THRESHOLD

    if prob >= HIGH_RISK_THRESHOLD:
        risk_level = "HIGH"
    elif prob >= FRAUD_THRESHOLD:
        risk_level = "MEDIUM"
    else:
        risk_level = "LOW"

    top_factors = model_bundle["explainer"].explain_instance(features_df, top_k=5)
    latency_ms = (time.perf_counter() - start_time) * 1000.0

    return PredictionResponse(
        transaction_id=tx.transaction_id,
        user_id=tx.user_id,
        fraud_probability=round(prob, 4),
        is_fraud=is_fraud,
        risk_level=risk_level,
        latency_ms=round(latency_ms, 2),
        top_risk_factors=[ShapFactor(**f) for f in top_factors],
        model_run_id=model_bundle["metadata"].get("run_id"),
    )
