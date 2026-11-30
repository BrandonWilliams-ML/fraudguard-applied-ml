from functools import lru_cache

import joblib
import pandas as pd

from app.config import FEATURE_COLUMNS, MODEL_PATH


@lru_cache(maxsize=1)
def load_artifact():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found at {MODEL_PATH}. Run `python -m app.train` first."
        )
    artifact = joblib.load(MODEL_PATH)
    if artifact.get("feature_columns") != FEATURE_COLUMNS:
        raise ValueError("Model feature schema does not match the API feature schema.")
    return artifact


def predict_one(features: dict) -> dict:
    artifact = load_artifact()
    frame = pd.DataFrame(
        [[features[column] for column in FEATURE_COLUMNS]],
        columns=FEATURE_COLUMNS,
    )
    probability = float(artifact["model"].predict_proba(frame)[0, 1])
    threshold = float(artifact["threshold"])
    prediction = int(probability >= threshold)
    return {
        "fraud_probability": probability,
        "threshold": threshold,
        "fraud_prediction": prediction,
    }
