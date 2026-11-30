import numpy as np

from app import explain
from app.config import FEATURE_COLUMNS


class FakeExplainer:
    def __init__(self, model, values):
        self.values = values

    def shap_values(self, frame):
        return self.values


def fake_features():
    return {
        column: 0.1
        for column in FEATURE_COLUMNS
    }


def test_explanations_are_sorted_by_absolute_shap_value(monkeypatch):
    values = np.zeros((1, len(FEATURE_COLUMNS)))

    # Deliberately assign contributions in an unsorted order.
    values[0, 0] = 0.2   # Time
    values[0, 1] = -1.5  # V1
    values[0, 2] = 0.7   # V2

    monkeypatch.setattr(
        explain,
        "load_artifact",
        lambda: {"model": object()},
    )
    monkeypatch.setattr(
        explain.shap,
        "TreeExplainer",
        lambda model: FakeExplainer(model, values),
    )

    result = explain.explain_one(fake_features(), top_k=3)

    assert len(result) == 3
    assert [item["feature"] for item in result] == ["V1", "V2", "Time"]
    assert result[0]["shap_value"] == -1.5
    assert result[0]["direction"] == "decreases_model_score"
    assert result[1]["direction"] == "increases_model_score"


def test_explanations_handle_three_dimensional_shap_output(monkeypatch):
    values = np.zeros((1, len(FEATURE_COLUMNS), 2))
    values[0, 0, 1] = 1.2
    values[0, 1, 1] = -0.8

    monkeypatch.setattr(
        explain,
        "load_artifact",
        lambda: {"model": object()},
    )
    monkeypatch.setattr(
        explain.shap,
        "TreeExplainer",
        lambda model: FakeExplainer(model, values),
    )

    result = explain.explain_one(fake_features(), top_k=2)

    assert len(result) == 2
    assert result[0]["feature"] == "Time"
    assert result[0]["shap_value"] == 1.2
    assert result[0]["direction"] == "increases_model_score"
    assert result[1]["shap_value"] == -0.8
    assert result[1]["direction"] == "decreases_model_score"


def test_explanations_return_requested_number_of_features(monkeypatch):
    values = np.arange(len(FEATURE_COLUMNS), dtype=float).reshape(1, -1)

    monkeypatch.setattr(
        explain,
        "load_artifact",
        lambda: {"model": object()},
    )
    monkeypatch.setattr(
        explain.shap,
        "TreeExplainer",
        lambda model: FakeExplainer(model, values),
    )

    result = explain.explain_one(fake_features(), top_k=3)

    assert len(result) == 3
