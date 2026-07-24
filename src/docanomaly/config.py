"""Central paths and hyperparameters, hardware-agnostic (auto-detects CUDA)."""
from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

DATA_RAW_DIR = REPO_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = REPO_ROOT / "data" / "processed"
MODELS_DIR = REPO_ROOT / "models"
REPORTS_DIR = REPO_ROOT / "reports"

MODEL_FILENAME = "model.pkl"

CLASS_NAMES = ["valid", "anomalous"]

KAGGLE_DATASET_SLUG = "urbikn/sroie-datasetv2"

IMAGE_SIZE = 224
SEED = 42

for _dir in (DATA_RAW_DIR, DATA_PROCESSED_DIR, MODELS_DIR, REPORTS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)
