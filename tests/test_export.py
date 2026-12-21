from pathlib import Path

import pytest

from facearchive.export import export_person, preview_person
from facearchive.library import Library


def album(tmp_path):
    library = Library(tmp_path / "data")
    root = tmp_path / "photos"
    root.mkdir()
    library.add_folder(root)
    photo = root / "example.jpg"
    photo.write_bytes(b"synthetic bytes")
    info = photo.stat()
    with library.connect() as db:
        folder = db.execute("SELECT id FROM folders").fetchone()[0]
        person = db.execute("INSERT INTO people(name) VALUES ('Test')").lastrowid
        identity = db.execute(
            "INSERT INTO photos(folder_id,path,mtime,size,thumbnail) VALUES (?,?,?,?,?)",
            (folder, str(photo.resolve()), info.st_mtime_ns, info.st_size, "fake"),
        ).lastrowid
        for _ in range(2):
            db.execute(
                "INSERT INTO faces(photo_id,person_id,x,y,w,h,embedding) VALUES (?,?,?,?,?,?,?)",
                (identity, person, 0, 0, 1, 1, b"synthetic"),
            )
    return library, root, photo, person


def test_export_copies_once_and_never_overwrites(tmp_path):
    library, root, photo, person = album(tmp_path)
    result = export_person(library, person, tmp_path)
    second = export_person(library, person, tmp_path)
    assert result.copied == second.copied == 1
    assert result.directory != second.directory
    assert [p.read_bytes() for p in result.directory.iterdir()] == [photo.read_bytes()]
    assert photo.read_bytes() == b"synthetic bytes"
    with pytest.raises(ValueError):
        export_person(library, person, root)


def test_changed_file_is_skipped(tmp_path):
    library, _, photo, person = album(tmp_path)
    photo.write_bytes(b"changed")
    result = export_person(library, person, tmp_path)
    assert result.skipped == 1
    assert not list(result.directory.iterdir())


def test_cancel_during_copy_removes_partial_output(tmp_path):
    library, _, photo, person = album(tmp_path)
    calls = iter([False, False, False, True])
    result = export_person(library, person, tmp_path, lambda: next(calls, True))
    assert result.cancelled
    assert result.copied == 0
    assert not list(result.directory.iterdir())
    assert Path(photo).read_bytes() == b"synthetic bytes"


def test_preview_counts_distinct_album_photos_and_original_bytes(tmp_path):
    library, _, photo, person = album(tmp_path)
    preview = preview_person(library, person)
    assert preview.photos == 1
    assert preview.bytes_required == photo.stat().st_size


def test_preview_rejects_unknown_person(tmp_path):
    library = Library(tmp_path / "data")
    with pytest.raises(ValueError, match="Choose a person"):
        preview_person(library, 999)
