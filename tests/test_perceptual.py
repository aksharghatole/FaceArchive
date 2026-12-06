import numpy as np
import pytest
from PIL import Image, ImageDraw

from facearchive.perceptual import hamming_distance, perceptual_hash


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


def test_hamming_distance_validates_hash_range():
    assert hamming_distance(0, (1 << 64) - 1) == 64
    with pytest.raises(ValueError):
        hamming_distance(-1, 0)
    with pytest.raises(ValueError):
        hamming_distance(1 << 64, 0)
