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
    # Constant or nearly constant images can leave tiny floating-point AC
    # residuals after the DCT. Normalize those numerical artifacts to zero
    # relative to the DC magnitude so uniform brightness cannot alter bits.
    dc_scale = max(abs(float(coefficients[0, 0])), 1.0)
    values = np.where(np.abs(values) <= dc_scale * 1e-6, 0.0, values)
    median = float(np.median(values))
    # Encode only the 63 AC coefficients. Including DC would make overall
    # brightness dominate the hash and waste one bit on a constant offset.
    bits = values > median
    result = 0
    for bit in bits:
        result = (result << 1) | int(bit)
    return result


def hamming_distance(left: int, right: int) -> int:
    """Return the number of differing bits between two perceptual hashes."""
    if not isinstance(left, int) or not isinstance(right, int):
        raise TypeError("Perceptual hashes must be integers.")
    if left < 0 or right < 0 or left >= 1 << 64 or right >= 1 << 64:
        raise ValueError("Perceptual hashes must fit in 64 bits.")
    return (left ^ right).bit_count()


def candidate_pairs(
    hashes: dict[int, int],
    *,
    max_distance: int = 4,
    max_candidates: int = 1_000_000,
) -> list[tuple[int, int]]:
    """Return bounded, verified pairs suitable for a similarity review queue.

    Eight exact 8-bit bands produce candidates without comparing every image to
    every other image. For thresholds up to seven bits, any qualifying pair must
    share at least one band. The candidate limit caps pair comparisons before
    distance checks; exceeding it raises instead of silently dropping results.
    """
    if not isinstance(max_distance, int) or not 0 <= max_distance <= 7:
        raise ValueError("max_distance must be an integer from 0 through 7.")
    if not isinstance(max_candidates, int) or max_candidates < 0:
        raise ValueError("max_candidates must be a non-negative integer.")

    buckets: list[dict[int, list[int]]] = [{} for _ in range(8)]
    for image_id, value in hashes.items():
        if not isinstance(image_id, int):
            raise TypeError("Image IDs must be integers.")
        hamming_distance(value, value)  # Validate even hashes with no matches.
        for band_index in range(8):
            band = (value >> (band_index * 8)) & 0xFF
            buckets[band_index].setdefault(band, []).append(image_id)

    candidates: set[tuple[int, int]] = set()
    comparisons = 0
    for buckets_by_value in buckets:
        for image_ids in buckets_by_value.values():
            pair_count = len(image_ids) * (len(image_ids) - 1) // 2
            if comparisons + pair_count > max_candidates:
                raise ValueError(
                    "Perceptual candidate limit exceeded; narrow the search "
                    "or raise max_candidates explicitly."
                )
            comparisons += pair_count
            for index, first_id in enumerate(image_ids):
                for second_index in range(index + 1, len(image_ids)):
                    second_id = image_ids[second_index]
                    candidates.add((min(first_id, second_id), max(first_id, second_id)))

    return sorted(
        pair
        for pair in candidates
        if hamming_distance(hashes[pair[0]], hashes[pair[1]]) <= max_distance
    )
