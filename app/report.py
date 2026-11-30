
import httpx

from app.config import ENABLE_LLM, OLLAMA_BASE_URL, OLLAMA_MODEL


def _format_percentage(value: float) -> str:
    """Convert a probability between 0 and 1 into a readable percentage."""
    return f"{value * 100:.3f}%"


def _format_direction(direction: str) -> str:
    """Convert SHAP direction labels into readable descriptions."""
    descriptions = {
        "increases_model_score": "increased the model's fraud score",
        "decreases_model_score": "decreased the model's fraud score",
    }
    return descriptions.get(direction, "contributed to the model's score")


def deterministic_report(prediction: dict, top_features: list[dict]) -> str:
    """Generate a factual investigation note without requiring an LLM."""

    is_flagged = bool(prediction["fraud_prediction"])

    if is_flagged:
        decision = "flagged this transaction for further review"
    else:
        decision = "did not flag this transaction"

    probability = _format_percentage(prediction["fraud_probability"])
    threshold = _format_percentage(prediction["threshold"])

    drivers = "; ".join(
        f'{item["feature"]} { _format_direction(item["direction"]) }'
        for item in top_features[:3]
    ) or "No feature attribution was available"

    return (
        f"The model {decision}. "
        f"The estimated fraud probability is {probability}, "
        f"compared with the decision threshold of {threshold}. "
        f"The largest local SHAP contributions were: {drivers}. "
        "SHAP values describe how individual features influenced the model's "
"output; they do not establish causation. This prediction is not proof "
"of fraud. A human investigator should review the transaction and relevant "
"supporting information before taking action."
    )


def investigation_report(prediction: dict, top_features: list[dict]) -> str:
    """Generate an optional AI-assisted investigation note."""

    fallback = deterministic_report(prediction, top_features)

    # The deterministic report works even when Ollama is unavailable.
    if not ENABLE_LLM:
        return fallback

    evidence = {
        "model_prediction": prediction["fraud_prediction"],
        "model_probability": _format_percentage(
            prediction["fraud_probability"]
        ),
        "decision_threshold": _format_percentage(
            prediction["threshold"]
        ),
        "top_shap_contributions": top_features,
    }

    prompt = (
        "You are assisting a financial fraud investigator. "
        "Write a concise, professional transaction-review note using "
        "ONLY the supplied evidence.\n\n"
        "STRICT RULES:\n"
        "1. Preserve the exact model prediction. Do not change the verdict.\n"
        "2. Do not claim that fraud is confirmed or proven.\n"
        "3. Do not invent transaction details, identity, location, intent, "
        "account history, or other missing information.\n"
        "4. Explain that SHAP values describe model contributions, "
        "not causation.\n"
        "5. Distinguish the estimated fraud probability from the decision "
        "threshold.\n"
        "6. Recommend human review before any consequential action.\n"
        "7. Do not make recommendations to block an account or accuse "
        "a customer.\n\n"
        f"Evidence:\n{evidence}\n\n"
        "Return only the investigation note."
    )

    try:
        response = httpx.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
            },
            timeout=20.0,
        )

        response.raise_for_status()

        generated_report = response.json().get("response", "").strip()

        return generated_report or fallback

    except (httpx.HTTPError, ValueError, KeyError):
        return fallback

