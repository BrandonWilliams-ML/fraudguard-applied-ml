
import pytest
from fastapi.testclient import TestClient

from app import main
from app.report import deterministic_report
from app.schemas import TransactionFeatures
from pydantic import ValidationError


client = TestClient(main.app)


def sample_payload():
    """Build a valid transaction using the real dataset feature names."""
    return {
        "Time": 1000.0,
        **{f"V{i}": 0.1 for i in range(1, 29)},
        "Amount": 25.0,
    }


def fake_prediction(probability=0.70, threshold=0.59):
    """Return a predictable model response for API tests."""
    return {
        "fraud_probability": probability,
        "threshold": threshold,
        "fraud_prediction": int(probability >= threshold),
    }


def fake_explanations():
    return [
        {
            "feature": "V14",
            "value": 0.1,
            "shap_value": 1.25,
            "direction": "increases_model_score",
        }
    ]


# --------------------------------------------------
# Schema tests
# --------------------------------------------------

def test_schema_accepts_expected_dataset_features():
    parsed = TransactionFeatures(**sample_payload())
    assert len(parsed.to_feature_dict()) == 30


def test_schema_rejects_unknown_columns():
    payload = sample_payload()
    payload["account_age"] = 12

    with pytest.raises(ValidationError):
        TransactionFeatures(**payload)


# --------------------------------------------------
# Investigation report tests
# --------------------------------------------------

def test_deterministic_report_does_not_claim_certainty():
    prediction = {
        "fraud_prediction": 1,
        "fraud_probability": 0.91,
        "threshold": 0.4,
    }

    report = deterministic_report(prediction, [])

    assert "not proof of fraud" in report
    assert "91.000%" in report
    assert "40.000%" in report
    assert "flagged this transaction" in report


# --------------------------------------------------
# Health endpoint tests
# --------------------------------------------------

def test_health_returns_200_when_model_is_loaded(monkeypatch):
    monkeypatch.setattr(
        main,
        "load_artifact",
        lambda: {"model": object()},
    )

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model_loaded": True,
    }


def test_health_reports_model_not_ready(monkeypatch):
    def missing_model():
        raise FileNotFoundError("Model unavailable")

    monkeypatch.setattr(main, "load_artifact", missing_model)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "model_not_ready",
        "model_loaded": False,
    }


# --------------------------------------------------
# Prediction endpoint tests
# --------------------------------------------------

def configure_fake_pipeline(monkeypatch, probability=0.70, threshold=0.59):
    """Replace model, SHAP and report dependencies with test doubles."""

    monkeypatch.setattr(
        main,
        "predict_one",
        lambda features: fake_prediction(probability, threshold),
    )

    monkeypatch.setattr(
        main,
        "explain_one",
        lambda features: fake_explanations(),
    )

    monkeypatch.setattr(
        main,
        "investigation_report",
        lambda prediction, explanations: "Test investigation report.",
    )


def test_predict_returns_success_for_valid_transaction(monkeypatch):
    configure_fake_pipeline(monkeypatch)

    response = client.post("/predict", json=sample_payload())

    assert response.status_code == 200

    body = response.json()

    assert body["fraud_probability"] == 0.70
    assert body["threshold"] == 0.59
    assert body["fraud_prediction"] == 1
    assert body["risk_level"] == "medium"
    assert len(body["top_features"]) == 1
    assert body["investigation_report"] == "Test investigation report."


def test_predict_returns_422_when_feature_is_missing():
    payload = sample_payload()
    del payload["V28"]

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_predict_returns_422_for_invalid_feature_type():
    payload = sample_payload()
    payload["Amount"] = "not-a-number"

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_predict_returns_422_for_unknown_feature():
    payload = sample_payload()
    payload["account_age"] = 12

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_predict_returns_503_when_model_is_missing(monkeypatch):
    def missing_model(features):
        raise FileNotFoundError("Model unavailable")

    monkeypatch.setattr(main, "predict_one", missing_model)

    response = client.post("/predict", json=sample_payload())

    assert response.status_code == 503


def test_predict_returns_sanitized_500_when_explanation_fails(monkeypatch):
    monkeypatch.setattr(
        main,
        "predict_one",
        lambda features: fake_prediction(),
    )

    def explanation_failure(features):
        raise RuntimeError("Internal test error")

    monkeypatch.setattr(main, "explain_one", explanation_failure)

    response = client.post("/predict", json=sample_payload())

    assert response.status_code == 500
    assert response.json()["detail"] == "Prediction failed."
    assert "Internal test error" not in response.text


# --------------------------------------------------
# Prediction threshold and risk-level tests
# --------------------------------------------------

@pytest.mark.parametrize(
    ("probability", "expected_prediction", "expected_risk"),
    [
        (0.20, 0, "low"),
        (0.40, 0, "medium"),
        (0.59, 1, "medium"),
        (0.85, 1, "high"),
    ],
)
def test_prediction_and_risk_level(
    monkeypatch,
    probability,
    expected_prediction,
    expected_risk,
):
    configure_fake_pipeline(
        monkeypatch,
        probability=probability,
        threshold=0.59,
    )

    response = client.post("/predict", json=sample_payload())

    assert response.status_code == 200

    body = response.json()

    assert body["fraud_prediction"] == expected_prediction
    assert body["risk_level"] == expected_risk
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert body["fraud_prediction"] == int(
        body["fraud_probability"] >= body["threshold"]
    )

