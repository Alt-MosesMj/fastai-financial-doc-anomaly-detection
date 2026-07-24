"""Fine-tune a FastAI vision learner to classify scanned financial documents
as valid or anomalous. Hardware-agnostic: FastAI/PyTorch pick up CUDA
automatically if present, otherwise fall back to CPU. Same script runs as a
quick local CPU smoke test (small --limit-samples, --epochs 1) or a full
GPU training run (e.g. on Kaggle).
"""
from __future__ import annotations

import argparse
from pathlib import Path

from fastai.metrics import F1Score, Precision, Recall, accuracy
from fastai.vision.all import (
    ImageDataLoaders,
    Resize,
    aug_transforms,
    resnet34,
    resnet50,
    vision_learner,
)

from docanomaly.config import DATA_PROCESSED_DIR, IMAGE_SIZE, MODEL_FILENAME, MODELS_DIR, SEED

ARCHS = {"resnet34": resnet34, "resnet50": resnet50}


def build_dataloaders(data_dir: Path, image_size: int, batch_size: int, seed: int):
    return ImageDataLoaders.from_folder(
        data_dir,
        train="train",
        valid="valid",
        item_tfms=Resize(image_size),
        batch_tfms=aug_transforms(max_rotate=8.0, max_zoom=1.05, max_lighting=0.2, max_warp=0.0),
        bs=batch_size,
        seed=seed,
    )


def train(
    data_dir: Path = DATA_PROCESSED_DIR,
    out_path: Path = MODELS_DIR / MODEL_FILENAME,
    arch: str = "resnet34",
    epochs: int = 4,
    batch_size: int = 32,
    image_size: int = IMAGE_SIZE,
    seed: int = SEED,
):
    dls = build_dataloaders(data_dir, image_size, batch_size, seed)
    print(f"Classes: {dls.vocab}, train={len(dls.train_ds)}, valid={len(dls.valid_ds)}")

    learn = vision_learner(
        dls,
        ARCHS[arch],
        metrics=[
            accuracy,
            F1Score(average="macro"),
            Precision(average="macro"),
            Recall(average="macro"),
        ],
    )
    learn.fine_tune(epochs)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    learn.export(out_path)
    print(f"Exported trained model to {out_path}")
    return learn


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_PROCESSED_DIR)
    parser.add_argument("--out-path", type=Path, default=MODELS_DIR / MODEL_FILENAME)
    parser.add_argument("--arch", choices=list(ARCHS), default="resnet34")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    train(
        data_dir=args.data_dir,
        out_path=args.out_path,
        arch=args.arch,
        epochs=args.epochs,
        batch_size=args.batch_size,
        image_size=args.image_size,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
