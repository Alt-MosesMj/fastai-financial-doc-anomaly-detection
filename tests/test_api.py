import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import api.main as api_main
from api.main import app, get_classifier
from docanomaly.inference import Prediction


class _FakeClassifier:
    def predict_bytes(self, data: bytes) -> Prediction:
        return Prediction(
            label="anomalous",
            confidence=0.91,
            probabilities={"anomalous": 0.91, "valid": 0.09},
        )


@pytest.fixture(autouse=True)
def reset_classifier_singleton():
    api_main._classifier = None
    yield
    api_main._classifier = None
    app.dependency_overrides.clear()


@pytest.fixture
def client():
    return TestClient(app)


def _sample_image_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color="green").save(buf, format="PNG")
    return buf.getvalue()


def test_predict_returns_prediction(client):
    app.dependency_overrides[get_classifier] = lambda: _FakeClassifier()

    response = client.post(
        "/predict", files={"file": ("receipt.png", _sample_image_bytes(), "image/png")}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["label"] == "anomalous"
    assert body["confidence"] == pytest.approx(0.91)
    assert body["filename"] == "receipt.png"


def test_predict_rejects_non_image_content_type(client):
    app.dependency_overrides[get_classifier] = lambda: _FakeClassifier()

    response = client.post(
        "/predict", files={"file": ("notes.txt", b"hello world", "text/plain")}
    )

    assert response.status_code == 400


def test_predict_rejects_oversized_file(client, monkeypatch):
    app.dependency_overrides[get_classifier] = lambda: _FakeClassifier()
    monkeypatch.setattr(api_main, "MAX_FILE_SIZE_BYTES", 10)

    response = client.post(
        "/predict", files={"file": ("receipt.png", _sample_image_bytes(), "image/png")}
    )

    assert response.status_code == 400


def test_predict_returns_503_when_no_model_available(client, monkeypatch):
    def _raise_not_found():
        raise FileNotFoundError("no model")

    monkeypatch.setattr(api_main, "DocumentAnomalyClassifier", lambda: _raise_not_found())

    response = client.post(
        "/predict", files={"file": ("receipt.png", _sample_image_bytes(), "image/png")}
    )

    assert response.status_code == 503


def test_health_reports_model_loaded_true(client, monkeypatch):
    monkeypatch.setattr(api_main, "DocumentAnomalyClassifier", lambda: _FakeClassifier())

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True}


def test_health_reports_degraded_when_model_missing(client, monkeypatch):
    def _raise_not_found():
        raise FileNotFoundError("no model")

    monkeypatch.setattr(api_main, "DocumentAnomalyClassifier", lambda: _raise_not_found())

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "degraded", "model_loaded": False}
