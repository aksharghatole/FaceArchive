import random
from io import BytesIO

from PIL import Image, ImageDraw, ImageOps

from facearchive.similarity import SimilarityIndex, visual_hash


def test_resized_gradient():
    image = Image.linear_gradient("L").rotate(90)
    assert visual_hash(image) == visual_hash(image.resize((128, 128)))
    assert visual_hash(image) != visual_hash(image.rotate(180))


def test_three_bit_candidate_and_exact_filter():
    index = SimilarityIndex()
    index.add(1, 0)
    index.add(2, 15)
    assert index.candidates(7) == {1: 3, 2: 1}
    assert index.candidates(0) == {1: 0}


def test_replacing_hash_removes_old_candidate():
    index = SimilarityIndex()
    index.add(1, 0)
    index.add(1, (1 << 64) - 1)
    assert index.candidates(0) == {}


def test_review_pairs():
    index = SimilarityIndex()
    index.add(3, 15)
    index.add(1, 0)
    index.add(2, 7)
    assert list(index.review_pairs(lambda: False)) == [(1, 2, 3), (2, 3, 1)]
    assert list(index.review_pairs(lambda: False, distance=1)) == [(2, 3, 1)]
    assert list(index.review_pairs(lambda: True)) == []


def test_dense_bands_emit_each_pair_once():
    index = SimilarityIndex()
    for photo_id in range(10):
        index.add(photo_id, 0)
    assert list(index.review_pairs(lambda: False)) == [
        (left, right, 0) for left in range(10) for right in range(left + 1, 10)
    ]
    pairs = index.review_pairs(lambda: False)
    assert next(pairs) == (0, 1, 0)
    pairs.close()


def test_review_pairs_match_brute_force():
    rng = random.Random(42)
    values = {}
    for group in range(20):
        base = rng.getrandbits(64)
        for variant in range(5):
            mask = sum(1 << bit for bit in rng.sample(range(64), variant))
            values[group * 5 + variant] = base ^ mask
    index = SimilarityIndex()
    for photo_id, value in values.items():
        index.add(photo_id, value)
    for distance in range(4):
        expected = {
            (left, right, delta)
            for left, a in values.items()
            for right, b in values.items()
            if left < right and (delta := (a ^ b).bit_count()) <= distance
        }
        actual = list(index.review_pairs(lambda: False, distance))
        assert set(actual) == expected
        assert len(actual) == len(expected)


def test_cancelled_review_skips_candidate_sorting():
    index = SimilarityIndex()
    for photo_id in range(100):
        index.add(photo_id, 0)
    calls = 0

    def cancelled():
        nonlocal calls
        calls += 1
        return calls >= 2

    assert list(index.review_pairs(cancelled)) == []
    assert calls == 2


def test_visual_hash_normalizes_exif_orientation():
    image = Image.new("RGB", (160, 120), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((12, 10, 70, 108), fill="navy")
    draw.ellipse((88, 24, 148, 84), fill="orange")
    exif = image.getexif()
    exif[274] = 6
    encoded = BytesIO()
    image.save(encoded, format="JPEG", quality=95, exif=exif)
    encoded.seek(0)

    with Image.open(encoded) as loaded:
        assert visual_hash(loaded) == visual_hash(ImageOps.exif_transpose(loaded))


def test_visual_hash_survives_jpeg_recompression():
    image = Image.new("RGB", (160, 120), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((12, 10, 70, 108), fill="navy")
    draw.ellipse((88, 24, 148, 84), fill="orange")
    encoded = BytesIO()
    image.save(encoded, format="JPEG", quality=92)
    encoded.seek(0)

    with Image.open(encoded) as recompressed:
        assert visual_hash(image) == visual_hash(recompressed)
