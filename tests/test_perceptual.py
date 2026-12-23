from io import BytesIO

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageOps

from facearchive.perceptual import candidate_pairs, hamming_distance, perceptual_hash


def patterned_image():
    image = Image.new("RGB", (160, 120), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((15, 15, 75, 105), fill="navy")
    draw.ellipse((85, 25, 145, 85), fill="orange")
    return image


def test_perceptual_hash_is_stable_and_size_independent():
    image = patterned_image()
    resized = image.resize((80, 60))
    assert perceptual_hash(image) == perceptual_hash(image.copy())
    assert hamming_distance(perceptual_hash(image), perceptual_hash(resized)) <= 4


def test_perceptual_hash_tolerates_small_brightness_change():
    image = patterned_image()
    brighter = Image.fromarray(
        np.clip(np.asarray(image, dtype=np.int16) + 18, 0, 255).astype(np.uint8)
    )
    assert hamming_distance(perceptual_hash(image), perceptual_hash(brighter)) <= 8


def test_perceptual_hash_normalizes_exif_orientation():
    image = patterned_image()
    exif = image.getexif()
    exif[274] = 6
    encoded = BytesIO()
    image.save(encoded, format="JPEG", quality=95, exif=exif)
    encoded.seek(0)

    with Image.open(encoded) as loaded:
        assert perceptual_hash(loaded) == perceptual_hash(ImageOps.exif_transpose(loaded))


def test_hamming_distance_validates_hash_range():
    assert hamming_distance(0, (1 << 64) - 1) == 64
    with pytest.raises(ValueError):
        hamming_distance(-1, 0)
    with pytest.raises(ValueError):
        hamming_distance(1 << 64, 0)


def test_candidate_pairs_returns_only_verified_pairs_in_stable_order():
    hashes = {30: 1 << 16, 20: 1, 10: 0}

    assert candidate_pairs(hashes, max_distance=1) == [(10, 20), (10, 30)]


def test_candidate_pairs_enforces_threshold_and_comparison_budget():
    with pytest.raises(ValueError):
        candidate_pairs({}, max_distance=8)

    with pytest.raises(ValueError, match="candidate limit"):
        candidate_pairs({1: 0, 2: 0, 3: 0}, max_candidates=23)


def test_candidate_pairs_validates_hashes_even_without_any_images():
    with pytest.raises(ValueError, match="64 bits"):
        candidate_pairs({1: 1 << 64})
    with pytest.raises(TypeError, match="Image IDs"):
        candidate_pairs({"one": 0})


def test_candidate_pairs_keeps_seven_bit_boundary_and_excludes_eight_bits():
    seven_bits = sum(1 << (band * 8) for band in range(7))
    eight_bits = seven_bits | (1 << 56)
    hashes = {1: 0, 2: seven_bits, 3: eight_bits}

    candidates = set(candidate_pairs(hashes, max_distance=7))

    # At distance seven the hashes still share one exact 8-bit band.
    assert (1, 2) in candidates
    assert (1, 3) not in candidates


def test_candidate_pairs_preserves_all_qualifying_pairs_for_each_supported_threshold():
    import random
    from itertools import combinations

    randomizer = random.Random(20261221)
    hashes = {image_id: randomizer.getrandbits(64) for image_id in range(1, 121)}
    # Include deliberately close pairs across multiple 8-bit bands.
    for image_id in range(1, 16):
        hashes[image_id + 120] = hashes[image_id] ^ (1 << (image_id % 64))

    for threshold in range(8):
        expected = {
            (left, right)
            for left, right in combinations(sorted(hashes), 2)
            if hamming_distance(hashes[left], hashes[right]) <= threshold
        }
        actual = set(candidate_pairs(hashes, max_distance=threshold, max_candidates=500_000))
        assert expected <= actual


def test_perceptual_hash_excludes_dc_brightness_coefficient():
    dark = Image.new("L", (64, 64), 24)
    bright = Image.new("L", (64, 64), 224)

    dark_hash = perceptual_hash(dark)
    bright_hash = perceptual_hash(bright)

    assert dark_hash == bright_hash
    assert bright_hash < 1 << 63
