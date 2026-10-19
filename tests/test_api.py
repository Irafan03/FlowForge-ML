from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from flowforge_ml.api import MODEL_ID, create_app
from flowforge_ml.data import load_data


MODEL_PATH = Path("artifacts/breast_cancer_logistic_regression.joblib")


@pytest.fixture
def client():
    with TestClient(create_app(MODEL_PATH)) as test_client:
        yield test_client


def valid_input() -> dict[str, float]:
    features, _, names = load_data()
    return {name: float(features.iloc[0][name]) for name in names}


def test_health_and_models_report_loaded_local_model(client):
    health = client.get("/health")
    models = client.get("/models")

    assert health.status_code == 200
    assert health.json() == {"status": "ok", "model_loaded": True, "ready": True}
    assert models.status_code == 200
    assert len(models.json()["models"]) == 1
    model = models.json()["models"][0]
    assert model["model_id"] == MODEL_ID
    assert model["feature_count"] == 30
    assert model["labels"] == ["malignant", "benign"]


def test_predict_with_existing_trained_model(client):
    response = client.post("/predict", json={"model_id": MODEL_ID, "input": valid_input()})

    assert response.status_code == 200
    result = response.json()
    assert result["model_id"] == MODEL_ID
    assert result["prediction"] in {"malignant", "benign"}
    assert 0 <= result["confidence"] <= 1
    assert set(result["raw_output"]) == {"malignant", "benign"}
    assert sum(result["raw_output"].values()) == pytest.approx(1.0)
    assert result["confidence"] == result["raw_output"][result["prediction"]]
    assert result["duration_ms"] >= 0


@pytest.mark.parametrize(
    "body",
    [
        {"model_id": MODEL_ID, "input": {"mean radius": "not-a-number"}},
        {"model_id": MODEL_ID, "input": {"mean radius": "NaN"}},
        {"model_id": MODEL_ID, "input": {"mean radius": 1.2, "extra feature": 4}},
        {"model_id": MODEL_ID, "input": {}},
        {"model_id": MODEL_ID},
    ],
)
def test_predict_rejects_invalid_input(client, body):
    response = client.post("/predict", json=body)

    assert response.status_code == 422


def test_predict_rejects_unknown_model_id(client):
    response = client.post("/predict", json={"model_id": "missing-model", "input": valid_input()})

    assert response.status_code == 404
    assert "Unknown model_id" in response.json()["detail"]


def test_missing_model_is_reported_and_inference_is_unavailable(tmp_path):
    missing_path = tmp_path / "missing-model.joblib"
    with TestClient(create_app(missing_path)) as test_client:
        health = test_client.get("/health")
        models = test_client.get("/models")
        prediction = test_client.post(
            "/predict", json={"model_id": MODEL_ID, "input": valid_input()}
        )

    assert health.json()["ready"] is False
    assert "Model file not found" in health.json()["error"]
    assert models.json() == {"models": []}
    assert prediction.status_code == 503


def test_inference_exception_returns_explicit_server_error(client):
    class BrokenModel:
        feature_names_in_ = list(valid_input())
        classes_ = [0, 1]

        def predict(self, _rows):
            raise RuntimeError("inference failure for test")

        def predict_proba(self, _rows):
            raise AssertionError("predict_proba should not run after predict fails")

    client.app.state.model = BrokenModel()
    response = client.post("/predict", json={"model_id": MODEL_ID, "input": valid_input()})

    assert response.status_code == 500
    assert "Model inference failed" in response.json()["detail"]
