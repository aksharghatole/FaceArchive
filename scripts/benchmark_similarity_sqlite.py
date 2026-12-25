"""Benchmark the real SQLite indexed near-duplicate candidate query.

Run with: python scripts/benchmark_similarity_sqlite.py
Only synthetic hashes are generated; no personal photos are read.
Python allocation metrics exclude SQLite's native page cache.
"""

import argparse
import json
import random
import tempfile
import time
import tracemalloc
from pathlib import Path

from facearchive.library import Library
from facearchive.similarity import HASH_VERSION


def bands(value: int) -> list[tuple[int, int]]:
    return [(band, (value >> (16 * band)) & 0xFFFF) for band in range(4)]


def benchmark(size: int, queries: int, seed: int) -> dict[str, int | float]:
    rng = random.Random(seed)
    values: list[int] = []
    for photo_id in range(size):
        value = rng.getrandbits(64)
        # Add a reproducible near-copy for a small fraction of records.
        if photo_id and photo_id % 1000 == 1:
            value = values[-1] ^ (1 << (photo_id % 64))
        values.append(value)

    with tempfile.TemporaryDirectory(prefix="facearchive-similarity-") as temporary:
        library = Library(Path(temporary) / "library")
        with library.connect() as db:
            folder = db.execute(
                "INSERT INTO folders(path) VALUES (?)", (temporary,)
            ).lastrowid
            db.executemany(
                """
                INSERT INTO photos(id, folder_id, path, mtime, size, thumbnail)
                VALUES (?, ?, ?, 1, 1, '')
                """,
                ((i + 1, folder, f"synthetic://{i + 1}") for i in range(size)),
            )
            db.executemany(
                """
                INSERT INTO photo_similarity(photo_id, mtime, size, version, hash)
                VALUES (?, 1, 1, ?, ?)
                """,
                (
                    (i + 1, HASH_VERSION, value.to_bytes(8, "big"))
                    for i, value in enumerate(values)
                ),
            )
            db.executemany(
                """
                INSERT INTO photo_similarity_bands(photo_id, band, value)
                VALUES (?, ?, ?)
                """,
                (
                    (i + 1, band, part)
                    for i, value in enumerate(values)
                    for band, part in bands(value)
                ),
            )

        sample_count = min(queries, size)
        stride = max(1, size // sample_count)
        anchors = list(range(0, size, stride))[:sample_count]
        latencies: list[float] = []
        candidate_total = match_total = 0
        tracemalloc.start()
        with library.connect() as db:
            for anchor_index in anchors:
                anchor = values[anchor_index]
                started = time.perf_counter()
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
                    (anchor_index + 1, anchor_index + 1, HASH_VERSION),
                ).fetchall()
                latencies.append(time.perf_counter() - started)
                candidate_total += len(rows)
                match_total += sum(
                    (anchor ^ int.from_bytes(row["hash"], "big")).bit_count() <= 3
                    for row in rows
                )
        _, peak_python_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        database_bytes = library.database.stat().st_size

    ordered = sorted(latencies)
    return {
        "photos": size,
        "queries": len(anchors),
        "candidate_rows": candidate_total,
        "verified_matches": match_total,
        "mean_query_ms": round(sum(latencies) * 1000 / len(latencies), 3),
        "p95_query_ms": round(ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))] * 1000, 3),
        "peak_python_mib": round(peak_python_bytes / (1024 * 1024), 2),
        "sqlite_file_mib": round(database_bytes / (1024 * 1024), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=[1_000, 10_000, 100_000])
    parser.add_argument("--queries", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261225)
    args = parser.parse_args()
    if not args.sizes or any(size < 1 for size in args.sizes) or args.queries < 1:
        parser.error("sizes and query count must be positive")
    print(json.dumps(
        [benchmark(size, args.queries, args.seed) for size in args.sizes],
        indent=2,
    ))


if __name__ == "__main__":
    main()
