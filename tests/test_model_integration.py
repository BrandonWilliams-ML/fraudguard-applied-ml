
import pytest

from app.config import FEATURE_COLUMNS, MODEL_PATH
from app.model import load_artifact, predict_one


def test_saved_model_loads_and_predicts():
    if not MODEL_PATH.exists():
        pytest.skip(
            "Trained model artifact not found. Run `python -m app.train` "
            "to enable this integration test."
        )

    # Use representative values with the same schema as the training data.
    features = {
        "Time": 1000.0,
        **{f"V{i}": 0.1 for i in range(1, 29)},
        "Amount": 25.0,
    }

    artifact = load_artifact()

    assert artifact["feature_columns"] == FEATURE_COLUMNS

    prediction = predict_one(features)

    assert 0.0 <= prediction["fraud_probability"] <= 1.0
    assert 0.0 <= prediction["threshold"] <= 1.0
    assert prediction["fraud_prediction"] in (0, 1)

    expected_prediction = int(
        prediction["fraud_probability"] >= prediction["threshold"]
    )
    assert prediction["fraud_prediction"] == expected_prediction

