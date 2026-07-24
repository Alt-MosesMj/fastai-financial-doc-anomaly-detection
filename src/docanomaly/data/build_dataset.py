"""Build the valid/anomalous training dataset from raw SROIE receipt scans.

For every real receipt image ("valid"), a matching synthetically-tampered
version ("anomalous") is generated via docanomaly.data.tamper, giving a
~1:1 balanced two-class dataset. Writes:

  data/processed/{train,valid,test}/{valid,anomalous}/*.jpg
  data/processed/manifest.csv   (filepath, split, label, tamper_type, source_image)
"""
from __future__ import annotations

import argparse
import csv
import random
import shutil
from pathlib import Path

from PIL import Image

from docanomaly.config import DATA_PROCESSED_DIR, IMAGE_SIZE, SEED
from docanomaly.data.download import ensure_sroie_downloaded
from docanomaly.data.tamper import apply_random_tamper

SPLIT_RATIOS = {"train": 0.7, "valid": 0.15, "test": 0.15}


def _collect_images(raw_dir: Path) -> list[Path]:
    images = sorted(set(raw_dir.rglob("*.jpg")) | set(raw_dir.rglob("*.jpeg")))
    return images


def _split_images(images: list[Path], seed: int) -> dict[str, list[Path]]:
    shuffled = images[:]
    random.Random(seed).shuffle(shuffled)
    n = len(shuffled)
    n_train = int(n * SPLIT_RATIOS["train"])
    n_valid = int(n * SPLIT_RATIOS["valid"])
    return {
        "train": shuffled[:n_train],
        "valid": shuffled[n_train : n_train + n_valid],
        "test": shuffled[n_train + n_valid :],
    }


def _load_resized(path: Path, size: int) -> Image.Image:
    img = Image.open(path).convert("RGB")
    img.thumbnail((size * 4, size * 4))  # cap resolution; keep aspect ratio, generous headroom
    return img


def build_dataset(
    raw_dir: Path | None = None,
    out_dir: Path = DATA_PROCESSED_DIR,
    limit: int | None = None,
    image_size: int = IMAGE_SIZE,
    seed: int = SEED,
) -> Path:
    raw_dir = raw_dir or ensure_sroie_downloaded()
    images = _collect_images(raw_dir)
    if not images:
        raise RuntimeError(f"No images found under {raw_dir}")
    if limit:
        images = images[:limit]

    splits = _split_images(images, seed)

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    manifest_rows = []

    for split, split_images in splits.items():
        valid_dir = out_dir / split / "valid"
        anomalous_dir = out_dir / split / "anomalous"
        valid_dir.mkdir(parents=True, exist_ok=True)
        anomalous_dir.mkdir(parents=True, exist_ok=True)

        for i, img_path in enumerate(split_images):
            img = _load_resized(img_path, image_size)

            valid_out = valid_dir / f"{img_path.stem}_valid.jpg"
            img.save(valid_out, quality=92)
            manifest_rows.append(
                {
                    "filepath": str(valid_out.relative_to(out_dir)),
                    "split": split,
                    "label": "valid",
                    "tamper_type": "none",
                    "source_image": img_path.name,
                }
            )

            donor_path = split_images[(i + 1) % len(split_images)]
            donor_img = _load_resized(donor_path, image_size)
            seed_for_sample = seed + hash((split, img_path.name)) % 10_000
            result = apply_random_tamper(img, donor_img, seed_for_sample)

            anomalous_out = anomalous_dir / f"{img_path.stem}_anomalous.jpg"
            result.image.save(anomalous_out, quality=92)
            manifest_rows.append(
                {
                    "filepath": str(anomalous_out.relative_to(out_dir)),
                    "split": split,
                    "label": "anomalous",
                    "tamper_type": result.tamper_type,
                    "source_image": img_path.name,
                }
            )

    manifest_path = out_dir / "manifest.csv"
    with open(manifest_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["filepath", "split", "label", "tamper_type", "source_image"]
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    print(f"Built dataset: {len(manifest_rows)} images across {len(splits)} splits -> {out_dir}")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=DATA_PROCESSED_DIR)
    parser.add_argument(
        "--limit", type=int, default=None, help="cap on source images (smoke tests)"
    )
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    build_dataset(
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        limit=args.limit,
        image_size=args.image_size,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
