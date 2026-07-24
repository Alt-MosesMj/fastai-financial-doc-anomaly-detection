"""Download the SROIE v2 scanned-receipts dataset (used as the "valid" class).

Primary path: kagglehub (handles caching + auth via ~/.kaggle/kaggle.json or
the KAGGLE_USERNAME/KAGGLE_KEY env vars). If kagglehub/credentials aren't
available, raises a clear error pointing at the manual fallback.
"""
from __future__ import annotations

import shutil
from pathlib import Path

from docanomaly.config import DATA_RAW_DIR, KAGGLE_DATASET_SLUG

MANUAL_FALLBACK_MSG = f"""
Could not auto-download the SROIE v2 dataset via kagglehub.

Manual fallback:
  1. Create a free Kaggle account and API token: https://www.kaggle.com/settings
     -> "Create New Token" downloads kaggle.json.
  2. Place it at ~/.kaggle/kaggle.json (chmod 600 on Linux/Mac), or set the
     KAGGLE_USERNAME / KAGGLE_KEY environment variables.
  3. Re-run this script, OR download manually from
     https://www.kaggle.com/datasets/{KAGGLE_DATASET_SLUG}
     and extract the contents into: {DATA_RAW_DIR}
"""


def ensure_sroie_downloaded(raw_dir: Path = DATA_RAW_DIR) -> Path:
    """Ensure SROIE v2 is present under raw_dir, downloading it if necessary.

    Returns the path to the raw dataset directory.
    """
    existing_images = list(raw_dir.rglob("*.jpg")) + list(raw_dir.rglob("*.jpeg"))
    if len(existing_images) >= 50:
        return raw_dir

    try:
        import kagglehub
    except ImportError as e:
        raise RuntimeError(MANUAL_FALLBACK_MSG) from e

    try:
        cached_path = kagglehub.dataset_download(KAGGLE_DATASET_SLUG)
    except Exception as e:
        raise RuntimeError(MANUAL_FALLBACK_MSG) from e

    cached_path = Path(cached_path)
    raw_dir.mkdir(parents=True, exist_ok=True)
    for item in cached_path.rglob("*"):
        if item.is_file():
            rel = item.relative_to(cached_path)
            dest = raw_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                shutil.copy2(item, dest)

    images = list(raw_dir.rglob("*.jpg")) + list(raw_dir.rglob("*.jpeg"))
    if len(images) < 50:
        raise RuntimeError(
            f"Downloaded dataset but found only {len(images)} images under {raw_dir}. "
            + MANUAL_FALLBACK_MSG
        )
    return raw_dir


if __name__ == "__main__":
    path = ensure_sroie_downloaded()
    n_images = len(list(path.rglob("*.jpg")) + list(path.rglob("*.jpeg")))
    print(f"SROIE v2 ready at {path} ({n_images} images)")
