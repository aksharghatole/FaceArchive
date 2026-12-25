from PIL import Image

from facearchive.library import Library
from facearchive.similarity import (
    HASH_VERSION,
    load_similarity_index,
    scan_similarity,
    similar_photos,
)


def test_incremental_cache(tmp_path):
    library = Library(tmp_path / "library")
    path = (tmp_path / "photo.png").resolve()
    Image.linear_gradient("L").save(path)
    info = path.stat()
    with library.connect() as db:
        folder = db.execute("INSERT INTO folders(path) VALUES (?)", (str(tmp_path),)).lastrowid
        db.execute(
            "INSERT INTO photos(folder_id,path,mtime,size,thumbnail) VALUES (?,?,?,?,?)",
            (folder, str(path), info.st_mtime_ns, info.st_size, "unused"),
        )

    def fail(stage, path, error):
        raise AssertionError((stage, path, error))

    def run():
        return scan_similarity(library, lambda: False, lambda total: None, fail)

    assert run() == 1
    assert run() == 0
    with library.connect() as db:
        db.execute("UPDATE photo_similarity SET version = 'old'")
    assert run() == 1
    with library.connect() as db:
        db.execute("UPDATE photo_similarity SET hash = ?", (b"bad",))
    assert run() == 1
    assert run() == 0
    with library.connect() as db:
        db.execute("UPDATE photo_similarity SET hash = '12345678'")
    assert load_similarity_index(library, lambda: False).candidates(0) == {}
    assert run() == 1
    assert run() == 0
    # Four rows are present, but one stale value would otherwise hide matches.
    with library.connect() as db:
        db.execute(
            "UPDATE photo_similarity_bands SET value = value ^ 1 WHERE photo_id = 1 AND band = 2"
        )
    assert run() == 1
    with library.connect() as db:
        cached = db.execute(
            "SELECT hash FROM photo_similarity WHERE photo_id = 1"
        ).fetchone()["hash"]
        bands = db.execute(
            "SELECT band, value FROM photo_similarity_bands WHERE photo_id = 1 ORDER BY band"
        ).fetchall()
    expected = int.from_bytes(cached, "big")
    assert [(row["band"], row["value"]) for row in bands] == [
        (band, (expected >> (16 * band)) & 0xFFFF) for band in range(4)
    ]
    assert run() == 0
    library.remove_folder(folder)
    with library.connect() as db:
        assert db.execute("SELECT count(*) FROM photo_similarity").fetchone()[0] == 0


def test_index_excludes_stale_cache(tmp_path):
    library = Library(tmp_path / "library")
    path = (tmp_path / "photo.png").resolve()
    Image.linear_gradient("L").save(path)
    info = path.stat()
    with library.connect() as db:
        folder = db.execute("INSERT INTO folders(path) VALUES (?)", (str(tmp_path),)).lastrowid
        photo = db.execute(
            "INSERT INTO photos(folder_id,path,mtime,size,thumbnail) VALUES (?,?,?,?,?)",
            (folder, str(path), info.st_mtime_ns, info.st_size, "unused"),
        ).lastrowid

    assert scan_similarity(library, lambda: False, lambda total: None, print) == 1
    assert load_similarity_index(library, lambda: False).candidates(0) == {photo: 0}
    with library.connect() as db:
        db.execute("UPDATE photos SET size = size + 1")
    assert load_similarity_index(library, lambda: False).candidates(0) == {}
    assert load_similarity_index(library, lambda: True) is None


def test_bounded_review_uses_current_hashes(tmp_path):
    library = Library(tmp_path / "library")
    with library.connect() as db:
        folder = db.execute("INSERT INTO folders(path) VALUES (?)", (str(tmp_path),)).lastrowid
        for i, value in enumerate((0, 1, 0, 7, 15, 0, 0), 1):
            db.execute(
                "INSERT INTO photos(id,folder_id,path,mtime,size,thumbnail) VALUES (?,?,?,?,?,?)",
                (i, folder, str(tmp_path / f"{i}.png"), 100, 200, "unused"),
            )
            db.execute(
                "INSERT INTO photo_similarity VALUES (?,?,?,?,?)",
                (i, 100, 200, HASH_VERSION, value.to_bytes(8, "big")),
            )
            db.executemany(
                "INSERT INTO photo_similarity_bands(photo_id, band, value) VALUES (?, ?, ?)",
                [(i, band, (value >> (16 * band)) & 0xFFFF) for band in range(4)],
            )
        db.execute("UPDATE photo_similarity SET version = 'old' WHERE photo_id = 6")
        db.execute("UPDATE photos SET mtime = 101 WHERE id = 7")

    closest = similar_photos(library, 1, lambda: False, limit=2)
    assert closest == [
        (0, 3, str(tmp_path / "3.png"), "unused"),
        (1, 2, str(tmp_path / "2.png"), "unused"),
    ]
    assert [row[1] for row in similar_photos(library, 1, lambda: False)] == [3, 2, 4]
    assert similar_photos(library, 6, lambda: False) is None
    assert similar_photos(library, 7, lambda: False) is None
    assert similar_photos(library, 1, lambda: True) == []
    with library.connect() as db:
        db.execute("UPDATE photo_similarity SET hash = '12345678' WHERE photo_id = 3")
    assert similar_photos(library, 3, lambda: False) is None
    assert [row[1] for row in similar_photos(library, 1, lambda: False)] == [2, 4]


def test_existing_hashes_backfill_sqlite_bands_without_rehashing(tmp_path, monkeypatch):
    library = Library(tmp_path / "library")
    path = str(tmp_path / "not-needed.jpg")
    with library.connect() as db:
        folder = db.execute("INSERT INTO folders(path) VALUES (?)", (str(tmp_path),)).lastrowid
        photo = db.execute(
            "INSERT INTO photos(folder_id,path,mtime,size,thumbnail) VALUES (?,?,?,?,?)",
            (folder, path, 123, 456, "unused"),
        ).lastrowid
        value = 0x1234567890ABCDEF
        db.execute(
            "INSERT INTO photo_similarity VALUES (?,?,?,?,?)",
            (photo, 123, 456, HASH_VERSION, value.to_bytes(8, "big")),
        )

    def should_not_hash(*_args):
        raise AssertionError("a current cached hash should only need band backfill")

    monkeypatch.setattr("facearchive.similarity.hash_photo", should_not_hash)
    assert scan_similarity(library, lambda: False, lambda _total: None, print) == 1
    with library.connect() as db:
        assert (
            db.execute(
                "SELECT count(*) FROM photo_similarity_bands WHERE photo_id = ?", (photo,)
            ).fetchone()[0]
            == 4
        )
        plan = db.execute(
            """
            EXPLAIN QUERY PLAN
            SELECT photo_id FROM photo_similarity_bands
            WHERE band = 0 AND value = ?
            """,
            ((value & 0xFFFF),),
        ).fetchall()
    assert any("photo_similarity_band_lookup" in row[3] for row in plan)
