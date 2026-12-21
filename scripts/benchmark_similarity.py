"""Reproducible, photo-free scalability benchmark for the perceptual candidate index.

Run with: python scripts/benchmark_similarity.py
The benchmark measures synthetic 64-bit hashes only; it never reads a photo library.
"""

import argparse
import json
import random
import time
import tracemalloc

from facearchive.similarity import SimilarityIndex


def benchmark(size: int, seed: int) -> dict[str, int | float]:
    rng = random.Random(seed)
    values: list[tuple[int, int]] = []
    for photo_id in range(size):
        value = rng.getrandbits(64)
        if photo_id and photo_id % 1000 == 1:
            value = values[-1][1] ^ (1 << (photo_id % 64))
        values.append((photo_id, value))

    index = SimilarityIndex()
    tracemalloc.start()
    started = time.perf_counter()
    for photo_id, value in values:
        index.add(photo_id, value)
    build_seconds = time.perf_counter() - started

    started = time.perf_counter()
    query_count = min(100, size)
    candidate_count = 0
    for _, value in values[:: max(1, size // query_count)][:query_count]:
        candidate_count += len(index.candidates(value))
    query_seconds = time.perf_counter() - started

    started = time.perf_counter()
    pair_count = sum(1 for _ in index.review_pairs(lambda: False))
    pair_seconds = time.perf_counter() - started
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "photos": size,
        "build_seconds": round(build_seconds, 4),
        "queries": query_count,
        "query_seconds": round(query_seconds, 4),
        "candidate_hits": candidate_count,
        "review_pairs": pair_count,
        "pair_scan_seconds": round(pair_seconds, 4),
        "peak_traced_mib": round(peak_bytes / (1024 * 1024), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        default=[1_000, 10_000, 100_000],
        help="synthetic library sizes (default: 1000 10000 100000)",
    )
    parser.add_argument("--seed", type=int, default=20261221)
    args = parser.parse_args()
    if not args.sizes or any(size < 1 for size in args.sizes):
        parser.error("all sizes must be positive integers")
    print(json.dumps([benchmark(size, args.seed) for size in args.sizes], indent=2))


if __name__ == "__main__":
    main()
