from fastapi import FastAPI, HTTPException

from app.explain import explain_one
from app.model import load_artifact, predict_one
from app.report import investigation_report
from app.schemas import TransactionFeatures

app = FastAPI(
    title="FraudGuard API",
    description="Explainable credit-card fraud inference. Research use only.",
    version="1.0.0",
)


@app.get("/health")
def health():
    try:
        load_artifact()
        return {"status": "ok", "model_loaded": True}
    except (FileNotFoundError, ValueError):
        return {"status": "model_not_ready", "model_loaded": False}


@app.post("/predict")
def predict(transaction: TransactionFeatures):
    try:
        features = transaction.to_feature_dict()
        prediction = predict_one(features)
        explanations = explain_one(features)
        report = investigation_report(prediction, explanations)

        probability = prediction["fraud_probability"]
        if probability >= 0.80:
            risk_level = "high"
        elif probability >= 0.30:
            risk_level = "medium"
        else:
            risk_level = "low"

        return {
            **prediction,
            "risk_level": risk_level,
            "top_features": explanations,
            "investigation_report": report,
            "disclaimer": "Research output only; model scores are not proof of fraud.",
        }
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        # Log the exception in a production service; avoid leaking internals to clients.
        raise HTTPException(status_code=500, detail="Prediction failed.") from exc
