import numpy as np
import pandas as pd
import shap

from app.config import FEATURE_COLUMNS
from app.model import load_artifact


def explain_one(features: dict, top_k: int = 5) -> list[dict]:
    artifact = load_artifact()
    model = artifact["model"]
    frame = pd.DataFrame(
        [[features[column] for column in FEATURE_COLUMNS]],
        columns=FEATURE_COLUMNS,
    )
    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(frame)

    # Binary XGBoost models generally return (rows, features); normalize defensively.
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[0, :, -1]
    else:
        values = values.reshape(-1)

    contributions = [
        {
            "feature": feature,
            "value": float(frame.iloc[0][feature]),
            "shap_value": float(shap_value),
            "direction": "increases_model_score" if shap_value > 0 else "decreases_model_score",
        }
        for feature, shap_value in zip(FEATURE_COLUMNS, values)
    ]
    return sorted(
        contributions,
        key=lambda item: abs(item["shap_value"]),
        reverse=True,
    )[:top_k]
