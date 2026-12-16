# FaceArchive agent instructions
Build an offline-first, native Windows photo organizer. Python 3.12, PySide6, OpenCV YuNet/SFace, SQLite, Pillow, NumPy. Use CPU-first inference; no cloud recognition, telemetry, accounts, or paid services.
- Never move, modify, or delete originals by default. Exports copy only; require explicit user action for destructive operations. Never upload photos, embeddings, metadata or paths. Keep personal data and real photo fixtures out of git, logs and CI.
- Store photo references, file identity, metadata, thumbnails and embeddings locally. Handle missing/disconnected drives without deleting records. Support incremental scans, cancellation, resume and background workers with bounded memory.
- Provide reviewable, reversible face grouping: naming, merge, split, reject incorrect matches, unknown faces, multi-person search. Do not assume model matches are ground truth.
- Prioritize a working end-to-end vertical slice: add folders, index images, view thumbnails, detect faces, create people albums and correct groups. Then duplicates, timeline, locations, smart albums, export, backup and video.
- Separate GUI, domain, storage, indexing, recognition and background workers. Use SQLite migrations, transactions and testable service boundaries.
- Use headless OpenCV wheels with PySide6 to avoid Qt conflicts. Check model and dependency licenses before redistribution; pin model versions/checksums. No runtime model downloads without explicit consent. Missing models must yield clear actionable UI.
- Use synthetic test fixtures; test EXIF rotation, corrupt files, Unicode paths, disconnected folders and cancellation. Run Ruff and pytest. Test actual Windows packaging via GitHub Actions; do not claim Windows behavior verified from Linux.
- Aim for 4 GB RAM compatibility and 100k photos; benchmark before claiming performance. Avoid quadratic full-library matching; introduce ANN indexing after benchmark and wheel compatibility checks.
- Maintain README, architecture notes, changelog and build instructions. Do not label incomplete features as working. Small coherent commits and clear PR descriptions.

## Project-specific development

Preserve the offline Windows photo library and read-only originals. Face recognition remains opt-in and local; never expose embeddings or identifiable personal fixtures. Favor bounded background operations and SQLite transaction safety. Run `python -m ruff check .`, `python -m ruff format --check .` and `python -m pytest -ra`; use Windows CI for package validation.

## Issue-first execution

- Work only in this assigned repository. Inspect relevant code, open issues and PRs, and actual CI; do not scan other repositories or change the scheduled rotation.
- Prioritize failing checks, unfinished eligible PRs and the highest-priority unblocked issue (P0 before P1, P2, P3). Verify the issue against current code and select a narrow, testable vertical slice. Avoid overlapping changes and duplicate issues.
- Scheduled development must produce substantive implementation, bug fixes or regression tests, not merely plans, documentation or status reports. If a PR can safely merge, verify required checks, conflicts and reviews first; after merging, implement the next independent slice in the same repository. If checks are pending, advance another non-overlapping slice when feasible; do not bypass checks or wait idly.
- Preserve existing project identity, features, privacy and saved data. No paid dependencies, destructive operations, secrets or unsupported device/release claims. Run applicable tests and create or update a branch and PR. Verify actual commit and PR links and distinguish local checks from CI or real-device testing.
- Include issue references and acceptance criteria in PRs. Report verified changes, check/merge status and concrete blockers only when execution genuinely cannot advance. Never claim unverified work.

## Starting backlog

- [P1: Find visually similar photos and near-duplicates with local perceptual hashing](https://github.com/aksharghatole/FaceArchive/issues/12)
- [P2: Add reviewable local-only photo collection exports](https://github.com/aksharghatole/FaceArchive/issues/16)

Use the current issue tracker as the source of truth; these are starting points, not a fixed queue. Add focused follow-ups only when useful.
