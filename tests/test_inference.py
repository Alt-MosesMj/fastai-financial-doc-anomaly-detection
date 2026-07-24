import io

import numpy as np
import pytest
from PIL import Image

import docanomaly.inference as inference_module
from docanomaly.inference import DocumentAnomalyClassifier


class _FakeDls:
    vocab = ["anomalous", "valid"]

    def test_dl(self, items, **kwargs):
        return items


class _FakeLearner:
    def __init__(self):
        self.dls = _FakeDls()

    def get_preds(self, dl):
        # pretend the model is confident this document is anomalous (index 0)
        return np.array([[0.87, 0.13]]), None


@pytest.fixture
def fake_model_path(tmp_path):
    path = tmp_path / "model.pkl"
    path.write_bytes(b"not a real learner, load_learner is mocked")
    return path


def test_missing_model_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        DocumentAnomalyClassifier(model_path=tmp_path / "does_not_exist.pkl")


def test_predict_returns_label_confidence_and_probabilities(monkeypatch, fake_model_path):
    monkeypatch.setattr(inference_module, "load_learner", lambda path: _FakeLearner())

    classifier = DocumentAnomalyClassifier(model_path=fake_model_path)
    image = Image.new("RGB", (50, 50), color="white")

    result = classifier.predict(image)

    assert result.label == "anomalous"
    assert result.confidence == pytest.approx(0.87)
    assert result.probabilities == {"anomalous": pytest.approx(0.87), "valid": pytest.approx(0.13)}


def test_predict_bytes_decodes_image(monkeypatch, fake_model_path):
    monkeypatch.setattr(inference_module, "load_learner", lambda path: _FakeLearner())

    classifier = DocumentAnomalyClassifier(model_path=fake_model_path)
    buf = io.BytesIO()
    Image.new("RGB", (50, 50), color="blue").save(buf, format="PNG")

    result = classifier.predict_bytes(buf.getvalue())

    assert result.label == "anomalous"
    assert 0.0 <= result.confidence <= 1.0
