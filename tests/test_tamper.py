import random

import numpy as np
import pytest
from PIL import Image

from docanomaly.data.tamper import (
    TAMPER_OPS,
    apply_random_tamper,
    copy_move,
    occlude_field,
    redact_tamper,
    scan_corruption,
    splice,
)


def _make_image(seed: int, size=(300, 400)) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, (*size[::-1], 3), dtype=np.uint8)
    return Image.fromarray(arr)


@pytest.fixture
def sample_image():
    return _make_image(1)


@pytest.fixture
def donor_image():
    return _make_image(2)


def _as_array(img):
    return np.array(img.convert("RGB"))


def test_copy_move_changes_pixels_preserves_size(sample_image):
    result = copy_move(sample_image, random.Random(0))
    assert result.tamper_type == "copy_move"
    assert result.image.size == sample_image.size
    assert not np.array_equal(_as_array(result.image), _as_array(sample_image))


def test_splice_changes_pixels_preserves_size(sample_image, donor_image):
    result = splice(sample_image, donor_image, random.Random(0))
    assert result.tamper_type == "splice"
    assert result.image.size == sample_image.size
    assert not np.array_equal(_as_array(result.image), _as_array(sample_image))


def test_redact_tamper_changes_pixels_preserves_size(sample_image):
    result = redact_tamper(sample_image, random.Random(0))
    assert result.tamper_type == "redact_tamper"
    assert result.image.size == sample_image.size
    assert not np.array_equal(_as_array(result.image), _as_array(sample_image))


def test_occlude_field_changes_pixels_preserves_size(sample_image):
    result = occlude_field(sample_image, random.Random(0))
    assert result.tamper_type == "occlude_field"
    assert result.image.size == sample_image.size
    assert not np.array_equal(_as_array(result.image), _as_array(sample_image))


@pytest.mark.parametrize("trial_seed", [1, 2, 3, 4])
def test_scan_corruption_changes_pixels(sample_image, trial_seed):
    result = scan_corruption(sample_image, random.Random(trial_seed))
    assert result.tamper_type == "scan_corruption"
    assert not np.array_equal(_as_array(result.image), _as_array(sample_image))


def test_apply_random_tamper_is_deterministic(sample_image, donor_image):
    result_a = apply_random_tamper(sample_image, donor_image, seed=123)
    result_b = apply_random_tamper(sample_image, donor_image, seed=123)
    assert result_a.tamper_type == result_b.tamper_type
    assert np.array_equal(_as_array(result_a.image), _as_array(result_b.image))


def test_apply_random_tamper_covers_all_ops(sample_image, donor_image):
    seen = set()
    for seed in range(200):
        result = apply_random_tamper(sample_image, donor_image, seed=seed)
        seen.add(result.tamper_type)
        if seen == set(TAMPER_OPS):
            break
    assert seen == set(TAMPER_OPS)
