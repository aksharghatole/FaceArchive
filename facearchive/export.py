"""Copy a person's indexed originals to a new local directory, never move them."""

import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import mkdtemp

from facearchive.scanner import open_original


@dataclass(frozen=True)
class ExportPreview:
    photos: int
    bytes_required: int


@dataclass(frozen=True)
class ExportResult:
    directory: Path
    copied: int
    skipped: int
    cancelled: bool


def preview_person(library, person):
    """Return distinct-photo count and original bytes for a person's full album."""
    with library.connect() as db:
        exists = db.execute("SELECT 1 FROM people WHERE id = ?", (person,)).fetchone()
        if not exists:
            raise ValueError("Choose a person in the library")
        row = db.execute(
            """
            SELECT count(*) AS photos, coalesce(sum(size), 0) AS bytes_required
            FROM photos
            WHERE id IN (SELECT DISTINCT photo_id FROM faces WHERE person_id = ?)
            """,
            (person,),
        ).fetchone()
    return ExportPreview(row["photos"], row["bytes_required"])


class ExportCancelled(Exception):
    pass


def copy_photo(photo, destination, cancelled):
    source = Path(photo["path"])
    if source.resolve(strict=True) != source:
        raise OSError("Photo path changed since indexing")
    expected = (photo["mtime"], photo["size"])
    # Use a short, unique filename even if the original filename is very long.
    target = destination / f"{photo['id']}{source.suffix.lower()}"
    created = False
    try:
        with open_original(source) as original:
            before = os.fstat(original.fileno())
            if (before.st_mtime_ns, before.st_size) != expected:
                raise OSError("Photo changed; scan again")
            with target.open("xb") as output:
                created = True
                while True:
                    if cancelled():
                        raise ExportCancelled
                    chunk = original.read(1024 * 1024)
                    if not chunk:
                        break
                    output.write(chunk)
                after = os.fstat(original.fileno())
                if (after.st_mtime_ns, after.st_size) != expected:
                    raise OSError("Photo changed during export")
                if not os.path.samestat(after, source.stat()):
                    raise OSError("Photo was replaced during export")
    except BaseException:
        if created:
            target.unlink(missing_ok=True)
        raise


def export_person(library, person, parent, cancelled=lambda: False, progress=lambda n, s: None):
    parent = Path(parent).resolve(strict=True)
    if not parent.is_dir():
        raise ValueError("Choose an existing directory")
    with library.connect() as db:
        roots = [Path(row["path"]).resolve() for row in db.execute("SELECT path FROM folders")]
        exists = db.execute("SELECT 1 FROM people WHERE id = ?", (person,)).fetchone()
    if not exists:
        raise ValueError("Choose a person in the library")
    if any(parent.is_relative_to(root) for root in [library.directory.resolve(), *roots]):
        raise ValueError("Choose a destination outside indexed and application folders")
    destination = Path(mkdtemp(prefix=f"FaceArchive-person-{person}-", dir=parent))
    copied = skipped = 0
    before = None
    while not cancelled():
        photos = library.photos(before, 128, person=person)
        if not photos:
            break
        for photo in photos:
            if cancelled():
                break
            try:
                copy_photo(photo, destination, cancelled)
            except ExportCancelled:
                return ExportResult(destination, copied, skipped, True)
            except OSError:
                skipped += 1
            else:
                copied += 1
            progress(copied, skipped)
        before = photos[-1]["id"]
    return ExportResult(destination, copied, skipped, cancelled())
