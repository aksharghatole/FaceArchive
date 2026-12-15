import pytest
from PIL import Image

from facearchive.similarity import hash_photo


def test_verified_original(tmp_path):
    path = (tmp_path / "photo.png").resolve()
    Image.linear_gradient("L").save(path)
    info = path.stat()
    original = path.read_bytes()
    assert isinstance(hash_photo(path, info.st_mtime_ns, info.st_size, lambda: False), int)
    assert path.read_bytes() == original
    with pytest.raises(OSError, match="changed since indexing"):
        hash_photo(path, info.st_mtime_ns - 1, info.st_size, lambda: False)


def test_cancel_before_open(tmp_path):
    assert hash_photo(tmp_path / "missing.png", 0, 0, lambda: True) is None
