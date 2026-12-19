import numpy as np

from facearchive.library import Library
from facearchive.recognition import Recognition


def test_match_ignores_invalid_and_rejected_prototypes(tmp_path):
    library = Library(tmp_path / "data")
    good = np.zeros(128, dtype="<f4")
    good[0] = 1
    invalid = np.full(128, np.nan, dtype="<f4")
    with library.connect() as db:
        folder = db.execute("INSERT INTO folders(path) VALUES ('synthetic')").lastrowid
        photo_ids = [
            db.execute(
                "INSERT INTO photos(folder_id,path,mtime,size,thumbnail,face_version) "
                "VALUES (?,?,0,0,'synthetic','test')",
                (folder, f"synthetic-{i}"),
            ).lastrowid
            for i in range(5)
        ]
        people = [db.execute("INSERT INTO people DEFAULT VALUES").lastrowid for _ in range(4)]
        for photo, person, vector, rejected in zip(
            photo_ids,
            people,
            [b"bad", invalid.tobytes(), good.tobytes(), good.tobytes()],
            [0, 0, 1, 0],
        ):
            db.execute(
                "INSERT INTO faces(photo_id,person_id,x,y,w,h,embedding,rejected) "
                "VALUES (?,?,0,0,1,1,?,?)",
                (photo, person, vector, rejected),
            )
        Recognition.store(db, photo_ids[-1], [((0, 0, 1, 1), good)])
        found = db.execute(
            "SELECT person_id FROM faces WHERE photo_id = ?", (photo_ids[-1],)
        ).fetchone()[0]
        assert found == people[-1]
