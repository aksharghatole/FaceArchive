from PIL import Image

from facearchive.library import Library
from facearchive.similarity import scan_similarity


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
    library.remove_folder(folder)
    with library.connect() as db:
        assert db.execute("SELECT count(*) FROM photo_similarity").fetchone()[0] == 0
