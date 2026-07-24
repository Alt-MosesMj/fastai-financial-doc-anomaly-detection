"""Inference wrapper around an exported FastAI learner."""
from __future__ import annotations

import io
import pathlib
import platform
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from fastai.vision.all import load_learner
from PIL import Image

from docanomaly.config import MODEL_FILENAME, MODELS_DIR


@contextmanager
def _cross_platform_path_patch():
    """FastAI's exported learner pickles concrete Path objects (WindowsPath/PosixPath) from
    whatever OS trained it. Loading a Windows-trained model on Linux (or vice versa) otherwise
    raises `NotImplementedError: cannot instantiate 'WindowsPath' on your system`. Temporarily
    alias the "foreign" Path class name to the native one so unpickling reconstructs a usable path.
    """
    is_windows = platform.system() == "Windows"
    foreign_name = "PosixPath" if is_windows else "WindowsPath"
    native_cls = pathlib.WindowsPath if is_windows else pathlib.PosixPath
    original = getattr(pathlib, foreign_name)
    setattr(pathlib, foreign_name, native_cls)
    try:
        yield
    finally:
        setattr(pathlib, foreign_name, original)


@dataclass
class Prediction:
    label: str
    confidence: float
    probabilities: dict[str, float]


class DocumentAnomalyClassifier:
    """Loads an exported FastAI learner once and serves predictions."""

    def __init__(self, model_path: Path = MODELS_DIR / MODEL_FILENAME):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"No trained model found at {self.model_path}. Run training first "
                "(see README: local smoke run or Kaggle notebook)."
            )
        with _cross_platform_path_patch():
            self.learn = load_learner(self.model_path)

    def predict(self, image: Image.Image) -> Prediction:
        # Uses get_preds via a single-item test_dl rather than Learner.predict(): the latter
        # reliably crashes the process (no traceback, native exit) on CPU with this fastai/torch
        # build, while get_preds -- the same path evaluate.py uses -- works correctly.
        image = image.convert("RGB")
        # num_workers=0: single-item inference gains nothing from multiprocess data loading, and
        # worker processes need /dev/shm that's small-by-default in Docker (crashes otherwise).
        dl = self.learn.dls.test_dl([image], num_workers=0)
        probs_batch, _ = self.learn.get_preds(dl=dl)
        probs = probs_batch[0]
        vocab = list(self.learn.dls.vocab)
        label_idx = int(probs.argmax())
        probabilities = {cls: float(probs[i]) for i, cls in enumerate(vocab)}
        return Prediction(
            label=vocab[label_idx],
            confidence=float(probs[label_idx]),
            probabilities=probabilities,
        )

    def predict_bytes(self, data: bytes) -> Prediction:
        image = Image.open(io.BytesIO(data))
        return self.predict(image)
