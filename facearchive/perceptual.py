"""Small, deterministic perceptual hashes for local image similarity review.

These hashes are candidate-generation signals, not proof that two photos depict
the same scene. Callers must keep results reviewable and never auto-delete files.
"""


from math import pi

import numpy as np
from PIL import Image, ImageOps

HASH_SIZE = 8
_DCT_SIZE = 32


def perceptual_hash(image: Image.Image) -> int:
    """Return a 64-bit DCT perceptual hash for an image-like Pillow object."""
    oriented = ImageOps.exif_transpose(image)
    pixels = np.asarray(
        oriented.convert("L").resize((_DCT_SIZE, _DCT_SIZE), Image.Resampling.LANCZOS),
        dtype=np.float32,
    )
    frequencies = np.arange(HASH_SIZE, dtype=np.float32)
    positions = np.arange(_DCT_SIZE, dtype=np.float32) + 0.5
    basis = np.cos((pi / _DCT_SIZE) * frequencies[:, None] * positions[None, :])
    coefficients = basis @ pixels @ basis.T

    # Exclude the DC coefficient so global brightness does not dominate.
    values = coefficients.flatten()[1:]
    median = float(np.median(values))
    bits = coefficients.flatten() > median
    result = 0
    for bit in bits[: HASH_SIZE * HASH_SIZE]:
        result = (result << 1) | int(bit)
    return result


def hamming_distance(left: int, right: int) -> int:
    """Return the number of differing bits between two perceptual hashes."""
    if not isinstance(left, int) or not isinstance(right, int):
        raise TypeError("Perceptual hashes must be integers.")
    if left < 0 or right < 0 or left >= 1 << 64 or right >= 1 << 64:
        raise ValueError("Perceptual hashes must fit in 64 bits.")
    return (left ^ right).bit_count()
