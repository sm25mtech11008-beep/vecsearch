import numpy as np
import pytest

from vecsearch import distance
from vecsearch.base import top_k


def test_l2_matches_numpy():
    rng = np.random.default_rng(0)
    query = rng.normal(size=8).astype(np.float32)
    targets = rng.normal(size=(50, 8)).astype(np.float32)

    got = distance.to_many(query, targets, distance.L2)
    expected = ((targets - query) ** 2).sum(axis=1)
    assert np.allclose(got, expected, atol=1e-4)


def test_matrix_matches_to_many():
    rng = np.random.default_rng(1)
    queries = rng.normal(size=(9, 6)).astype(np.float32)
    targets = rng.normal(size=(40, 6)).astype(np.float32)

    block = distance.matrix(queries, targets, distance.L2)
    for i, query in enumerate(queries):
        assert np.allclose(block[i], distance.to_many(query, targets, distance.L2),
                           atol=1e-3)


def test_matrix_chunking_is_transparent():
    rng = np.random.default_rng(2)
    queries = rng.normal(size=(20, 4)).astype(np.float32)
    targets = rng.normal(size=(30, 4)).astype(np.float32)
    whole = distance.matrix(queries, targets, distance.L2, chunk=1000)
    chunked = distance.matrix(queries, targets, distance.L2, chunk=3)
    assert np.allclose(whole, chunked, atol=1e-4)


def test_cosine_preparation_normalises():
    vectors = np.array([[3.0, 4.0], [0.0, 2.0]], dtype=np.float32)
    prepared = distance.prepare(vectors, distance.COSINE)
    assert np.allclose(np.linalg.norm(prepared, axis=1), 1.0, atol=1e-5)


def test_prepare_survives_zero_vectors():
    prepared = distance.prepare(np.zeros((2, 3), dtype=np.float32), distance.COSINE)
    assert np.isfinite(prepared).all()


def test_counter_tracks_comparisons():
    counter = distance.DistanceCounter()
    counter.add(5)
    counter.add(3)
    assert int(counter) == 8
    counter.reset()
    assert int(counter) == 0


def test_unknown_metric_raises():
    with pytest.raises(ValueError):
        distance.check_metric("manhattan")


def test_top_k_returns_sorted_smallest():
    dists = np.array([5.0, 1.0, 4.0, 2.0, 3.0], dtype=np.float32)
    ids = np.array([10, 11, 12, 13, 14])
    labels, best = top_k(dists, ids, 3)
    assert labels.tolist() == [11, 13, 14]
    assert np.allclose(best, [1.0, 2.0, 3.0])


def test_top_k_handles_k_larger_than_input():
    dists = np.array([2.0, 1.0], dtype=np.float32)
    ids = np.array([0, 1])
    labels, _ = top_k(dists, ids, 10)
    assert labels.tolist() == [1, 0]
