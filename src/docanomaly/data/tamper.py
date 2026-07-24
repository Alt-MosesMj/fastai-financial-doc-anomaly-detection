"""Synthetic anomaly generation for scanned financial documents.

There is no public dataset of real fraudulent/anomalous financial documents
(for obvious privacy and legal reasons), so this module manufactures the
"anomalous" class from real, valid scanned receipts using the tampering
operations most commonly described in the document-forensics literature
(copy-move, splicing, redaction/tamper, occlusion) plus realistic scan
corruption. Every operation is deterministic given a seed and pure
CPU/PIL/OpenCV image processing -- no GPU or model required.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageFilter

TAMPER_OPS = ["copy_move", "splice", "redact_tamper", "scan_corruption", "occlude_field"]


@dataclass
class TamperResult:
    image: Image.Image
    tamper_type: str


def _to_array(img: Image.Image) -> np.ndarray:
    return np.array(img.convert("RGB"))


def _to_image(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def _random_box(w: int, h: int, rng: random.Random, min_frac=0.08, max_frac=0.22):
    box_w = int(w * rng.uniform(min_frac, max_frac))
    box_h = int(h * rng.uniform(min_frac, max_frac))
    x = rng.randint(0, max(1, w - box_w))
    y = rng.randint(0, max(1, h - box_h))
    return x, y, box_w, box_h


def copy_move(img: Image.Image, rng: random.Random) -> TamperResult:
    """Duplicate a rectangular region elsewhere on the same page (forged duplicate line item)."""
    arr = _to_array(img).copy()
    h, w = arr.shape[:2]
    x, y, bw, bh = _random_box(w, h, rng)
    patch = arr[y : y + bh, x : x + bw].copy()

    for _ in range(20):
        dx, dy, _, _ = _random_box(w, h, rng, min_frac=0.08, max_frac=0.08)
        if abs(dx - x) > bw or abs(dy - y) > bh:
            break
    dx = min(dx, w - bw)
    dy = min(dy, h - bh)

    arr[dy : dy + bh, dx : dx + bw] = patch
    return TamperResult(_to_image(arr), "copy_move")


def splice(img: Image.Image, donor: Image.Image, rng: random.Random) -> TamperResult:
    """Paste a crop from a *different* receipt onto this one (foreign inserted content)."""
    arr = _to_array(img).copy()
    h, w = arr.shape[:2]
    donor_arr = _to_array(donor.resize((w, h)))

    x, y, bw, bh = _random_box(w, h, rng)
    patch = donor_arr[y : y + bh, x : x + bw]

    tx, ty, _, _ = _random_box(w, h, rng)
    tx = min(tx, w - bw)
    ty = min(ty, h - bh)
    arr[ty : ty + bh, tx : tx + bw] = patch
    return TamperResult(_to_image(arr), "splice")


def redact_tamper(img: Image.Image, rng: random.Random) -> TamperResult:
    """Whiteout + patch-blur a region, simulating an altered total/date/redaction."""
    arr = _to_array(img).copy()
    h, w = arr.shape[:2]
    x, y, bw, bh = _random_box(w, h, rng, min_frac=0.05, max_frac=0.15)

    region = arr[y : y + bh, x : x + bw]
    fill_color = np.median(region.reshape(-1, 3), axis=0)
    arr[y : y + bh, x : x + bw] = fill_color

    patch_img = _to_image(arr[y : y + bh, x : x + bw])
    patch_img = patch_img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(1.5, 3.5)))
    arr[y : y + bh, x : x + bw] = _to_array(patch_img)
    return TamperResult(_to_image(arr), "redact_tamper")


def scan_corruption(img: Image.Image, rng: random.Random) -> TamperResult:
    """Heavy noise / motion blur / skew / JPEG artifacts, simulating a low-quality scan."""
    arr = _to_array(img).astype(np.float32)
    h, w = arr.shape[:2]

    choice = rng.choice(["noise", "motion_blur", "skew", "contrast"])

    if choice == "noise":
        noise = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(
            0, rng.uniform(15, 35), arr.shape
        )
        arr = arr + noise
    elif choice == "motion_blur":
        k_size = rng.choice([9, 13, 17])
        kernel = np.zeros((k_size, k_size))
        kernel[k_size // 2, :] = 1.0 / k_size
        arr = cv2.filter2D(arr, -1, kernel)
    elif choice == "skew":
        angle = rng.uniform(6, 16) * rng.choice([-1, 1])
        center = (w // 2, h // 2)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        arr = cv2.warpAffine(
            arr, matrix, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255)
        )
    else:  # contrast
        factor = rng.uniform(0.35, 0.6) * rng.choice([1, -1]) + 1
        arr = (arr - 128) * factor + 128

    result_img = _to_image(arr)

    if rng.random() < 0.5:
        import io

        buf = io.BytesIO()
        result_img.save(buf, format="JPEG", quality=rng.randint(15, 35))
        buf.seek(0)
        result_img = Image.open(buf).convert("RGB")

    return TamperResult(result_img, "scan_corruption")


def occlude_field(img: Image.Image, rng: random.Random) -> TamperResult:
    """Black out a region entirely, simulating a missing/obscured required field."""
    arr = _to_array(img).copy()
    h, w = arr.shape[:2]
    x, y, bw, bh = _random_box(w, h, rng, min_frac=0.10, max_frac=0.25)
    arr[y : y + bh, x : x + bw] = 0
    return TamperResult(_to_image(arr), "occlude_field")


def apply_random_tamper(
    img: Image.Image, donor: Image.Image, seed: int
) -> TamperResult:
    """Deterministically apply one randomly chosen tamper operation given a seed."""
    rng = random.Random(seed)
    op = rng.choice(TAMPER_OPS)
    if op == "copy_move":
        return copy_move(img, rng)
    if op == "splice":
        return splice(img, donor, rng)
    if op == "redact_tamper":
        return redact_tamper(img, rng)
    if op == "scan_corruption":
        return scan_corruption(img, rng)
    return occlude_field(img, rng)
