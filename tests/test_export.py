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


def test_export_handles_duplicate_basenames_and_unicode_paths(tmp_path):
    library, root, first, person = album(tmp_path)
    second_root = tmp_path / "旅行写真"
    second_root.mkdir()
    second = second_root / first.name
    second.write_bytes(b"second synthetic photo")
    library.add_folder(second_root)
    info = second.stat()
    with library.connect() as db:
        folder = db.execute(
            "SELECT id FROM folders WHERE path = ?", (str(second_root.resolve()),)
        ).fetchone()[0]
        identity = db.execute(
            "INSERT INTO photos(folder_id,path,mtime,size,thumbnail) VALUES (?,?,?,?,?)",
            (folder, str(second.resolve()), info.st_mtime_ns, info.st_size, "fake-second"),
        ).lastrowid
        db.execute(
            "INSERT INTO faces(photo_id,person_id,x,y,w,h,embedding) VALUES (?,?,?,?,?,?,?)",
            (identity, person, 0, 0, 1, 1, b"synthetic"),
        )

    result = export_person(library, person, tmp_path)
    exported = list(result.directory.iterdir())
    assert result.copied == 2
    assert len(exported) == 2
    assert {path.read_bytes() for path in exported} == {
        b"synthetic bytes",
        b"second synthetic photo",
    }
    assert first.read_bytes() == b"synthetic bytes"
    assert second.read_bytes() == b"second synthetic photo"


def test_export_skips_missing_photo_and_continues(tmp_path):
    library, root, missing, person = album(tmp_path)
    available = root / "available.jpg"
    available.write_bytes(b"available synthetic photo")
    info = available.stat()
    with library.connect() as db:
        folder = db.execute("SELECT id FROM folders").fetchone()[0]
        identity = db.execute(
            "INSERT INTO photos(folder_id,path,mtime,size,thumbnail) VALUES (?,?,?,?,?)",
            (folder, str(available.resolve()), info.st_mtime_ns, info.st_size, "available"),
        ).lastrowid
        db.execute(
            "INSERT INTO faces(photo_id,person_id,x,y,w,h,embedding) VALUES (?,?,?,?,?,?,?)",
            (identity, person, 0, 0, 1, 1, b"synthetic"),
        )
    missing.unlink()

    result = export_person(library, person, tmp_path)
    assert result.copied == 1
    assert result.skipped == 1
    assert [path.read_bytes() for path in result.directory.iterdir()] == [
        b"available synthetic photo"
    ]
    assert available.read_bytes() == b"available synthetic photo"


def test_cancel_between_photos_keeps_completed_copy_and_reports_partial_result(tmp_path):
    library, root, first, person = album(tmp_path)
    second = root / "second.jpg"
    second.write_bytes(b"second synthetic photo")
    info = second.stat()
    with library.connect() as db:
        folder = db.execute("SELECT id FROM folders").fetchone()[0]
        identity = db.execute(
            "INSERT INTO photos(folder_id,path,mtime,size,thumbnail) VALUES (?,?,?,?,?)",
            (folder, str(second.resolve()), info.st_mtime_ns, info.st_size, "second"),
        ).lastrowid
        db.execute(
            "INSERT INTO faces(photo_id,person_id,x,y,w,h,embedding) VALUES (?,?,?,?,?,?,?)",
            (identity, person, 0, 0, 1, 1, b"synthetic"),
        )

    cancelled = False

    def stop_after_first(copied, skipped):
        nonlocal cancelled
        if copied == 1:
            cancelled = True

    result = export_person(library, person, tmp_path, lambda: cancelled, stop_after_first)

    assert result.cancelled
    assert result.copied == 1
    assert result.skipped == 0
    exported = list(result.directory.iterdir())
    assert len(exported) == 1
    assert exported[0].read_bytes() in {
        b"synthetic bytes",
        b"second synthetic photo",
    }
    assert first.read_bytes() == b"synthetic bytes"
    assert second.read_bytes() == b"second synthetic photo"


def test_export_includes_photos_beyond_first_album_page(tmp_path):
    library, root, first, person = album(tmp_path)
    expected = {b"synthetic bytes"}
    with library.connect() as db:
        folder = db.execute("SELECT id FROM folders").fetchone()[0]
        for index in range(130):
            content = f"synthetic photo {index}".encode()
            photo = root / f"page-{index}.jpg"
            photo.write_bytes(content)
            info = photo.stat()
            identity = db.execute(
                "INSERT INTO photos(folder_id,path,mtime,size,thumbnail) VALUES (?,?,?,?,?)",
                (folder, str(photo.resolve()), info.st_mtime_ns, info.st_size, "synthetic"),
            ).lastrowid
            db.execute(
                "INSERT INTO faces(photo_id,person_id,x,y,w,h,embedding) VALUES (?,?,?,?,?,?,?)",
                (identity, person, 0, 0, 1, 1, b"synthetic"),
            )
            expected.add(content)

    result = export_person(library, person, tmp_path)

    exported = list(result.directory.iterdir())
    assert result.copied == 131
    assert result.skipped == 0
    assert len(exported) == 131
    assert {path.read_bytes() for path in exported} == expected
    assert first.read_bytes() == b"synthetic bytes"


def test_replaced_source_identity_is_skipped_and_partial_output_removed(tmp_path, monkeypatch):
    import facearchive.export as export_module

    library, _, photo, person = album(tmp_path)
    monkeypatch.setattr(export_module.os.path, "samestat", lambda _opened, _current: False)

    result = export_person(library, person, tmp_path)

    assert result.copied == 0
    assert result.skipped == 1
    assert list(result.directory.iterdir()) == []
    assert photo.read_bytes() == b"synthetic bytes"
