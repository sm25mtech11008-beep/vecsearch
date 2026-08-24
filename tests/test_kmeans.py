import numpy as np
import pytest

from vecsearch import kmeans
from vecsearch.kmeans import assign


def test_recovers_well_separated_clusters():
    rng = np.random.default_rng(0)
    centres = np.array([[0, 0], [10, 10], [0, 10], [10, 0]], dtype=np.float32)
    labels = rng.integers(0, 4, size=400)
    data = centres[labels] + rng.normal(0, 0.3, size=(400, 2)).astype(np.float32)

    result = kmeans(data, k=4, seed=0)

    # Labels may be permuted, so check the partition rather than the ids.
    for true_cluster in range(4):
        found = result.assignments[labels == true_cluster]
        assert len(set(found.tolist())) == 1, "a true cluster was split"
    assert len(set(result.assignments.tolist())) == 4


def test_inertia_decreases_with_more_clusters():
    rng = np.random.default_rng(1)
    data = rng.normal(size=(500, 8)).astype(np.float32)
    coarse = kmeans(data, k=4, seed=0).inertia
    fine = kmeans(data, k=16, seed=0).inertia
    assert fine < coarse


def test_assign_matches_bruteforce():
    rng = np.random.default_rng(2)
    data = rng.normal(size=(200, 5)).astype(np.float32)
    centres = rng.normal(size=(7, 5)).astype(np.float32)

    got, _ = assign(data, centres)
    expected = np.array([
        int(np.argmin(((centres - row) ** 2).sum(axis=1))) for row in data
    ])
    assert np.array_equal(got, expected)


def test_no_empty_clusters_on_duplicate_heavy_data():
    data = np.repeat(np.array([[0.0, 0.0], [5.0, 5.0]], dtype=np.float32), 50, axis=0)
    result = kmeans(data, k=4, seed=0)
    assert result.centroids.shape[0] == 4
    assert np.isfinite(result.centroids).all()


def test_rejects_bad_k():
    with pytest.raises(ValueError):
        kmeans(np.zeros((10, 3), dtype=np.float32), k=0)
