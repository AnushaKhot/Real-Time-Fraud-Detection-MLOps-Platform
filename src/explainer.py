import shap
import pandas as pd
import numpy as np
from typing import Dict, Any, List


class FraudExplainer:
    """Wraps SHAP TreeExplainer for real-time per-transaction explanations."""

    def __init__(self, model, feature_columns: List[str]):
        self.model = model
        self.feature_columns = feature_columns
        self.explainer = shap.TreeExplainer(model)

    def explain_instance(self, features_df: pd.DataFrame, top_k: int = 5) -> List[Dict[str, Any]]:
        """Return top-K features driving the fraud prediction."""
        shap_values = self.explainer.shap_values(features_df[self.feature_columns])

        # Handle binary shape differences across shap/xgboost versions
        if isinstance(shap_values, list):
            vals = shap_values[1][0]
        elif shap_values.ndim == 2:
            vals = shap_values[0]
        else:
            vals = np.array(shap_values).flatten()

        row = features_df.iloc[0]
        contributions = []
        for idx, col in enumerate(self.feature_columns):
            shap_val = float(vals[idx])
            contributions.append({
                "feature": col,
                "value": round(float(row[col]), 4),
                "shap_value": round(shap_val, 4),
                "impact": "increases_risk" if shap_val > 0 else "decreases_risk",
            })

        contributions.sort(key=lambda x: abs(x["shap_value"]), reverse=True)
        return contributions[:top_k]
