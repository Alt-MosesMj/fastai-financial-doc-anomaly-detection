"""FastAPI inference service for the document anomaly classifier."""
from __future__ import annotations

import logging

from fastapi import Depends, FastAPI, HTTPException, UploadFile
from PIL import UnidentifiedImageError

from api.schemas import HealthResponse, PredictionResponse
from docanomaly.inference import DocumentAnomalyClassifier

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("docanomaly.api")

MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024

app = FastAPI(
    title="Financial Document Anomaly Detection API",
    description="Classifies scanned financial documents as valid or anomalous.",
    version="0.1.0",
)

_classifier: DocumentAnomalyClassifier | None = None


def _load_classifier() -> DocumentAnomalyClassifier:
    """Lazily instantiate the model singleton once per process."""
    global _classifier
    if _classifier is None:
        _classifier = DocumentAnomalyClassifier()
    return _classifier


def get_classifier() -> DocumentAnomalyClassifier:
    """FastAPI dependency. Overridden with a mock in tests; raises 503 if no model is present."""
    try:
        return _load_classifier()
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    try:
        _load_classifier()
        return HealthResponse(status="ok", model_loaded=True)
    except FileNotFoundError:
        return HealthResponse(status="degraded", model_loaded=False)


@app.post("/predict", response_model=PredictionResponse)
async def predict(
    file: UploadFile, classifier: DocumentAnomalyClassifier = Depends(get_classifier)
) -> PredictionResponse:
    if file.content_type is None or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    data = await file.read()
    if len(data) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(status_code=400, detail="File too large (max 10MB)")

    try:
        prediction = classifier.predict_bytes(data)
    except UnidentifiedImageError as e:
        raise HTTPException(status_code=400, detail="Could not read image file") from e

    logger.info(
        "prediction filename=%s label=%s confidence=%.4f",
        file.filename,
        prediction.label,
        prediction.confidence,
    )

    return PredictionResponse(
        filename=file.filename or "unknown",
        label=prediction.label,
        confidence=prediction.confidence,
        probabilities=prediction.probabilities,
    )
