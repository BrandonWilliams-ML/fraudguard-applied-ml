
import httpx

from app import report


def sample_prediction():
    return {
        "fraud_prediction": 1,
        "fraud_probability": 0.91,
        "threshold": 0.59,
    }


def sample_features():
    return [
        {
            "feature": "V14",
            "value": -2.1,
            "shap_value": 1.25,
            "direction": "increases_model_score",
        }
    ]


def test_investigation_report_uses_deterministic_report_when_llm_disabled(
    monkeypatch,
):
    monkeypatch.setattr(report, "ENABLE_LLM", False)

    def unexpected_request(*args, **kwargs):
        raise AssertionError("Ollama should not be called")

    monkeypatch.setattr(report.httpx, "post", unexpected_request)

    result = report.investigation_report(
        sample_prediction(),
        sample_features(),
    )

    assert result == report.deterministic_report(
        sample_prediction(),
        sample_features(),
    )


def test_investigation_report_falls_back_when_ollama_is_unavailable(
    monkeypatch,
):
    monkeypatch.setattr(report, "ENABLE_LLM", True)

    def failed_request(*args, **kwargs):
        raise httpx.ConnectError("Ollama is unavailable")

    monkeypatch.setattr(report.httpx, "post", failed_request)

    result = report.investigation_report(
        sample_prediction(),
        sample_features(),
    )

    assert result == report.deterministic_report(
        sample_prediction(),
        sample_features(),
    )


def test_investigation_report_uses_successful_ollama_response(monkeypatch):
    monkeypatch.setattr(report, "ENABLE_LLM", True)

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "response": "This transaction warrants human review."
            }

    def successful_request(url, json, timeout):
        assert url.endswith("/api/generate")
        assert json["model"] == report.OLLAMA_MODEL
        assert json["stream"] is False
        assert "not causation" in json["prompt"]
        return FakeResponse()

    monkeypatch.setattr(report.httpx, "post", successful_request)

    result = report.investigation_report(
        sample_prediction(),
        sample_features(),
    )

    assert result == "This transaction warrants human review."


def test_investigation_report_falls_back_when_ollama_returns_empty_text(
    monkeypatch,
):
    monkeypatch.setattr(report, "ENABLE_LLM", True)

    class EmptyResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"response": "   "}

    monkeypatch.setattr(
        report.httpx,
        "post",
        lambda *args, **kwargs: EmptyResponse(),
    )

    result = report.investigation_report(
        sample_prediction(),
        sample_features(),
    )

    assert result == report.deterministic_report(
        sample_prediction(),
        sample_features(),
    )

