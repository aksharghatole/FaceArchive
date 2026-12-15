from PIL import Image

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
