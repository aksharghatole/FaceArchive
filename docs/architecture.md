# Architecture

The PySide6 window owns navigation, review controls and scan status. It launches a
single background scan worker and receives progress and results through Qt signals.
The GUI paginates the SQLite gallery and requests thumbnails from the local cache.
A Qt lock file prevents multiple instances from editing the same library.

`Library` owns the SQLite schema, connection lifetime, browsing queries and manual
face corrections. Connections belong to the thread that opens them. Foreign keys
cascade when folders or photos leave the index. WAL allows photo browsing while
the worker commits a scan batch. Person album queries start with the indexed face
assignments and use an additional indexed membership check for two-person searches.

The scanner reads originals without writing to them. It checks timestamps and
sizes, records which paths it sees, and commits progress in batches. Only a complete
folder traversal removes entries for absent files. Thumbnails are written by atomic
replacement and cleaned separately from original files. Image decoding has a pixel
limit and checks file identity when opening. Scan diagnostics stay in memory.

Exact-duplicate scanning groups indexed file sizes in SQLite and hashes candidates
in cancellable chunks. Unchanged paths reuse stored SHA-256 values. The scanner
clears a stored hash when the indexed file's timestamp or size changes. Duplicate
queries use a partial index over known hashes and file sizes.

Visual similarity is opt-in and separate from exact-duplicate matching. The scanner
stores versioned 64-bit difference hashes locally, keyed by photo identity
(modification time and size), and refreshes stale or malformed cache entries in
batches. The review index splits each hash into four 16-bit bands: any pair within
the supported three-bit Hamming threshold must share at least one band. Candidate
pairs are deduplicated and then checked with exact Hamming distance. This avoids
an all-pairs scan for sparse, well-distributed hashes; dense buckets can still
produce many candidates, so review remains cancellable and the benchmark measures
that worst-case-sensitive cost rather than promising a fixed runtime.

Run the synthetic, photo-free scalability benchmark from the repository root:

```powershell
.venv\\Scripts\\python scripts/benchmark_similarity.py
```

It reports index-build time, 100 candidate-query timings, review-pair scan time
and traced peak memory at 1k, 10k and 100k synthetic hashes. Results are machine-
dependent and are not a Windows performance guarantee. The benchmark uses seeded
random hashes with sparse near-match probes; it contains no personal images or
paths. Adjust `--sizes` and `--seed` to reproduce other workloads.

The timeline stores a calendar date and indexes it with the photo ID for stable
keyset pagination. Capture dates are extracted during indexing and backfilled
from image headers for older records. Other EXIF fields stay in the originals.

Recognition runs in the scan worker and is opt-in. YuNet detects faces and landmarks.
SFace aligns crops and computes normalized embeddings. Matching compares each new
embedding with a representative from each compatible album in bounded batches.
Face assignments and photos are updated transactionally. Review and correct matches
in the app. A replacement image or model version can require new review.

The Windows workflow builds an unsigned one-folder executable with PyInstaller.
It verifies the official model checksums at build time and smoke-tests inference
with generated images. The application loads the packaged models or local models
and has no runtime network client.
