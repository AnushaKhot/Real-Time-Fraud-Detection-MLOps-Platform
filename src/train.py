import json
import os
import joblib
import numpy as np
import mlflow
import mlflow.xgboost
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from src.config import (
    ARTIFACTS_DIR,
    MODEL_PATH,
    METADATA_PATH,
    MLFLOW_TRACKING_URI,
    MLFLOW_EXPERIMENT_NAME,
    FEATURE_COLUMNS,
    FRAUD_THRESHOLD,
)
from src.data_generator import generate_dataset, engineer_features


def train_and_log_model(n_samples: int = 10000, fraud_ratio: float = 0.08):
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    print(f"[1/4] Generating {n_samples} synthetic transactions (fraud ratio={fraud_ratio})...")
    raw_df = generate_dataset(n_samples=n_samples, fraud_ratio=fraud_ratio, seed=42)
    df = engineer_features(raw_df)

    X = df[FEATURE_COLUMNS]
    y = df["is_fraud"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Handle class imbalance using scale_pos_weight
    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = round(neg_count / max(pos_count, 1), 2)

    params = {
        "n_estimators": 200,
        "max_depth": 5,
        "learning_rate": 0.08,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "scale_pos_weight": scale_pos_weight,
        "eval_metric": "aucpr",
        "random_state": 42,
        "n_jobs": -1,
    }

    print("[2/4] Training XGBoost classifier & logging to MLflow...")
    with mlflow.start_run(run_name="xgboost_fraud_v1") as run:
        model = XGBClassifier(**params)
        model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

        y_proba = model.predict_proba(X_test)[:, 1]
        y_pred = (y_proba >= FRAUD_THRESHOLD).astype(int)

        metrics = {
            "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
            "pr_auc": round(float(average_precision_score(y_test, y_proba)), 4),
            "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        }
        cm = confusion_matrix(y_test, y_pred).tolist()

        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.xgboost.log_model(model, artifact_path="model")

        # Save local artifacts for FastAPI serving
        joblib.dump(model, MODEL_PATH)
        metadata = {
            "run_id": run.info.run_id,
            "experiment_name": MLFLOW_EXPERIMENT_NAME,
            "features": FEATURE_COLUMNS,
            "threshold": FRAUD_THRESHOLD,
            "metrics": metrics,
            "confusion_matrix": cm,
        }
        with open(METADATA_PATH, "w") as f:
            json.dump(metadata, f, indent=2)

    print("[3/4] Model training complete!")
    print(f"      ROC-AUC:   {metrics['roc_auc']}")
    print(f"      PR-AUC:    {metrics['pr_auc']}")
    print(f"      Precision: {metrics['precision']}")
    print(f"      Recall:    {metrics['recall']}")
    print(f"      F1-Score:  {metrics['f1_score']}")
    print(f"      Confusion Matrix: {cm}")
    print(f"[4/4] Saved model -> {MODEL_PATH}")
    print(f"      Saved metadata -> {METADATA_PATH}")
    print(f"      MLflow run logged under -> {MLFLOW_TRACKING_URI}")


if __name__ == "__main__":
    train_and_log_model()
