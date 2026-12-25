"""Local visual similarity primitives; matches are review candidates, not proof."""

import heapq
import os
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path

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

    def review_pairs(self, cancelled, distance=3):
        """Yield each unordered candidate pair once, with its Hamming distance."""
        if not 0 <= distance <= 3:
            raise ValueError("Supported Hamming distance is 0 to 3")
        ordered_bands = {}
        for photo_id in sorted(self._hashes):
            if cancelled():
                return
            value = self._hashes[photo_id]
            # Visit matching bands without materializing a union of candidate IDs.
            keys = self._keys(value)
            for band, key in enumerate(keys):
                if cancelled():
                    return
                if key not in ordered_bands:
                    if cancelled():
                        return
                    ordered_bands[key] = sorted(self._bands.get(key, ()))
                bucket = ordered_bands[key]
                for offset in range(bisect_right(bucket, photo_id), len(bucket)):
                    if cancelled():
                        return
                    other_id = bucket[offset]
                    other = self._hashes[other_id]
                    if any(previous in self._keys(other) for previous in keys[:band]):
                        continue
                    delta = (value ^ other).bit_count()
                    if delta <= distance:
                        yield photo_id, other_id, delta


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


def _band_values(value):
    """Return the four exact 16-bit bands used for indexed candidate lookup."""
    return [(band, (value >> (16 * band)) & 0xFFFF) for band in range(4)]


def scan_similarity(library, cancelled, progress, report_issue):
    """Populate hashes and their indexed bands in bounded, resumable batches."""
    after = total = 0
    with library.connect() as db:
        # Validate cached bands against the authoritative hash, not just their
        # row count. A stale but complete band set can silently hide matches.
        db.create_function(
            "similarity_band",
            2,
            lambda raw, band: (
                (int.from_bytes(raw, "big") >> (16 * band)) & 0xFFFF
                if isinstance(raw, bytes) and len(raw) == 8
                else -1
            ),
        )
        while not cancelled():
            rows = db.execute(
                """
                SELECT p.id, p.path, p.mtime, p.size,
                    CASE WHEN h.mtime = p.mtime AND h.size = p.size
                        AND h.version = ? AND typeof(h.hash) = 'blob'
                        AND length(h.hash) = 8 THEN h.hash END AS cached_hash
                FROM photos p LEFT JOIN photo_similarity h ON h.photo_id = p.id
                WHERE p.id > ? AND (h.photo_id IS NULL OR h.mtime != p.mtime
                    OR h.size != p.size OR h.version != ?
                    OR typeof(h.hash) != 'blob' OR length(h.hash) != 8
                    OR (SELECT count(*) FROM photo_similarity_bands b
                        WHERE b.photo_id = h.photo_id) != 4
                    OR EXISTS (
                        SELECT 1 FROM photo_similarity_bands b
                        WHERE b.photo_id = h.photo_id
                          AND b.value != similarity_band(h.hash, b.band)
                    ))
                ORDER BY p.id LIMIT 32
                """,
                (HASH_VERSION, after, HASH_VERSION),
            ).fetchall()
            if not rows:
                break
            for row in rows:
                if cancelled():
                    break
                path = Path(row["path"])
                cached = row["cached_hash"]
                if isinstance(cached, bytes) and len(cached) == 8:
                    value = int.from_bytes(cached, "big")
                else:
                    try:
                        value = hash_photo(path, row["mtime"], row["size"], cancelled)
                    except (OSError, ValueError, Image.DecompressionBombError) as error:
                        report_issue("Visual similarity", path, error)
                        continue
                if cancelled():
                    break
                if value is None:
                    continue
                with db:
                    db.execute(
                        """
                        INSERT OR REPLACE INTO photo_similarity
                        SELECT id, mtime, size, ?, ? FROM photos
                        WHERE id = ? AND path = ? AND mtime = ? AND size = ?
                        """,
                        (
                            HASH_VERSION,
                            value.to_bytes(8, "big"),
                            row["id"],
                            row["path"],
                            row["mtime"],
                            row["size"],
                        ),
                    )
                    db.execute(
                        "DELETE FROM photo_similarity_bands WHERE photo_id = ?",
                        (row["id"],),
                    )
                    db.executemany(
                        """
                        INSERT INTO photo_similarity_bands(photo_id, band, value)
                        VALUES (?, ?, ?)
                        """,
                        [(row["id"], band, part) for band, part in _band_values(value)],
                    )
                total += 1
                progress(total)
            after = rows[-1]["id"]
    return total


def load_similarity_index(library, cancelled):
    """Build an index from current-version hashes matching indexed photo identity."""
    index = SimilarityIndex()
    with library.connect() as db:
        rows = db.execute(
            """
            SELECT h.photo_id, h.hash FROM photo_similarity h
            JOIN photos p ON p.id = h.photo_id
            WHERE h.version = ? AND h.mtime = p.mtime AND h.size = p.size
            ORDER BY h.photo_id
            """,
            (HASH_VERSION,),
        )
        for row in rows:
            if cancelled():
                return None
            if isinstance(row["hash"], bytes) and len(row["hash"]) == 8:
                index.add(row["photo_id"], int.from_bytes(row["hash"], "big"))
    return None if cancelled() else index


def similar_photos(library, photo_id, cancelled, *, limit=51, distance=3):
    """Return bounded, indexed (distance, id, path, thumbnail) review matches.

    Candidate retrieval uses the four-band SQLite index. At distance <= 3,
    every true match shares at least one 16-bit band with the anchor.
    """
    if limit < 1 or not 0 <= distance <= 3:
        raise ValueError("Invalid similarity review bounds")
    if cancelled():
        return []
    with library.connect() as db:
        db.execute("BEGIN")
        anchor = db.execute(
            """
            SELECT h.hash FROM photo_similarity h JOIN photos p ON p.id = h.photo_id
            WHERE p.id = ? AND h.version = ? AND h.mtime = p.mtime
                AND h.size = p.size AND typeof(h.hash) = 'blob' AND length(h.hash) = 8
            """,
            (photo_id, HASH_VERSION),
        ).fetchone()
        if anchor is None:
            return None
        value = int.from_bytes(anchor["hash"], "big")
        indexed = db.execute(
            "SELECT count(*) FROM photo_similarity_bands WHERE photo_id = ?",
            (photo_id,),
        ).fetchone()[0]
        if indexed != 4:
            return []
        rows = db.execute(
            """
            SELECT DISTINCT p.id, h.hash
            FROM photo_similarity_bands anchor_band
            JOIN photo_similarity_bands candidate_band
              ON candidate_band.band = anchor_band.band
             AND candidate_band.value = anchor_band.value
            JOIN photo_similarity h ON h.photo_id = candidate_band.photo_id
            JOIN photos p ON p.id = h.photo_id
            WHERE anchor_band.photo_id = ? AND candidate_band.photo_id != ?
              AND h.version = ? AND h.mtime = p.mtime AND h.size = p.size
              AND typeof(h.hash) = 'blob' AND length(h.hash) = 8
            """,
            (photo_id, photo_id, HASH_VERSION),
        )
        # Keep only the best requested results while streaming candidates.
        # Dense hash buckets can contain many matches; retaining every match
        # here would make the review limit ineffective for memory usage.
        best = []
        for row in rows:
            if cancelled():
                return []
            delta = (value ^ int.from_bytes(row["hash"], "big")).bit_count()
            if delta > distance:
                continue
            match_id = row["id"]
            candidate = (-delta, -match_id, delta, match_id)
            if len(best) < limit:
                heapq.heappush(best, candidate)
            elif (delta, match_id) < (best[0][2], best[0][3]):
                heapq.heapreplace(best, candidate)
        result = []
        for delta, match_id in sorted((item[2], item[3]) for item in best):
            if cancelled():
                return []
            row = db.execute(
                "SELECT path, thumbnail FROM photos WHERE id = ?", (match_id,)
            ).fetchone()
            result.append((delta, match_id, row["path"], row["thumbnail"]))
    return [] if cancelled() else result
