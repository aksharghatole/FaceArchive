"""Local visual similarity primitives; matches are review candidates, not proof."""

import os
from collections import defaultdict

from PIL import Image, ImageOps

from facearchive.scanner import MAX_PIXELS, open_original, ordinary

HASH_VERSION = "dhash64-v1"


def visual_hash(image: Image.Image) -> int:
    """Normalize orientation and scale before comparing adjacent luminance."""
    normalized = ImageOps.exif_transpose(image).convert("L")
    pixels = list(normalized.resize((9, 8), Image.Resampling.LANCZOS).getdata())
    result = 0
    for y in range(8):
        for x in range(8):
            result = (result << 1) | int(pixels[y * 9 + x] > pixels[y * 9 + x + 1])
    return result


class SimilarityIndex:
    """Four 16-bit bands guarantee candidate recall for distance <= 3."""

    def __init__(self):
        self._hashes = {}
        self._bands = defaultdict(set)

    @staticmethod
    def _keys(value):
        if not 0 <= value < 1 << 64:
            raise ValueError("Expected a 64-bit unsigned hash")
        return [(i, (value >> (16 * i)) & 0xFFFF) for i in range(4)]

    def add(self, photo_id, value):
        keys = self._keys(value)
        if photo_id in self._hashes:
            for key in self._keys(self._hashes[photo_id]):
                self._bands[key].discard(photo_id)
                if not self._bands[key]:
                    del self._bands[key]
        self._hashes[photo_id] = value
        for key in keys:
            self._bands[key].add(photo_id)

    def candidates(self, value, distance=3):
        if not 0 <= distance <= 3:
            raise ValueError("Supported Hamming distance is 0 to 3")
        ids = set()
        for key in self._keys(value):
            ids.update(self._bands.get(key, ()))
        return {
            photo_id: delta
            for photo_id in ids
            if (delta := (value ^ self._hashes[photo_id]).bit_count()) <= distance
        }


def hash_photo(path, mtime, size, cancelled):
    """Read a verified indexed original without writing to disk."""
    if cancelled():
        return None
    if path.resolve(strict=True) != path:
        raise OSError("Photo path now resolves to a different location")
    with open_original(path) as stream:
        initial = os.fstat(stream.fileno())
        if (initial.st_mtime_ns, initial.st_size) != (mtime, size):
            raise OSError("Photo changed since indexing")
        with Image.open(stream) as image:
            if image.width * image.height > MAX_PIXELS:
                raise ValueError("Image exceeds the decoding limit")
            value = visual_hash(image)
        if cancelled():
            return None
        current = path.lstat()
        if (
            not ordinary(current)
            or not os.path.samestat(initial, current)
            or (current.st_mtime_ns, current.st_size) != (mtime, size)
        ):
            raise OSError("Photo changed while hashing")
        return value
