"""Tests for the real-data loaders and the real-label filter machinery.

The Fashion-MNIST tests skip cleanly when the download is absent, so the suite
still passes on a fresh clone. Run ``python scripts/fetch_data.py`` to enable
them.
"""

import gzip
import os

import numpy as np
import pytest

from vecsearch import (FASHION_MNIST_CLASSES, label_mask, load_fashion_mnist,
                       make_clusters, read_idx)
from vecsearch.metrics import mask_locality

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "data", "fashion-mnist")
has_data = pytest.mark.skipif(
    not os.path.exists(os.path.join(DATA_DIR, "train-labels-idx1-ubyte.gz")),
    reason="Fashion-MNIST not downloaded; run scripts/fetch_data.py",
)


def _write_idx(path, array):
    """Write an array out in IDX format so the reader can be tested standalone."""
    header = bytes([0, 0, 0x08, array.ndim])
    for size in array.shape:
        header += int(size).to_bytes(4, "big")
    with gzip.open(path, "wb") as handle:
        handle.write(header + array.astype(np.uint8).tobytes())


def test_read_idx_round_trip(tmp_path):
    original = np.arange(2 * 3 * 4, dtype=np.uint8).reshape(2, 3, 4)
    path = str(tmp_path / "sample-idx3-ubyte.gz")
    _write_idx(path, original)
    np.testing.assert_array_equal(read_idx(path), original)


def test_read_idx_rejects_non_idx(tmp_path):
    path = str(tmp_path / "bad.gz")
    with gzip.open(path, "wb") as handle:
        handle.write(b"not an idx file at all")
    with pytest.raises(ValueError):
        read_idx(path)


def test_read_idx_rejects_truncated(tmp_path):
    path = str(tmp_path / "short-idx1-ubyte.gz")
    with gzip.open(path, "wb") as handle:
        handle.write(bytes([0, 0, 0x08, 1]) + (99).to_bytes(4, "big") + b"only-a-few")
    with pytest.raises(ValueError, match="expected"):
        read_idx(path)


@pytest.mark.parametrize("selectivity", [0.01, 0.05, 0.2, 0.5, 1.0])
def test_label_mask_hits_exact_selectivity(selectivity):
    labels = np.repeat(np.arange(10), 200)
    mask = label_mask(labels, selectivity, seed=0)
    assert mask.sum() == round(selectivity * labels.size)


def test_label_mask_prefers_whole_classes():
    """At a selectivity that is a clean multiple of the class size, the mask
    should be exactly a union of classes -- not a scatter across all of them."""
    labels = np.repeat(np.arange(10), 200)
    mask = label_mask(labels, 0.3, seed=0)
    counts = np.bincount(labels[mask], minlength=10)
    assert sorted(counts)[-3:] == [200, 200, 200]
    assert (counts == 0).sum() == 7


def test_label_mask_rejects_bad_selectivity():
    labels = np.repeat(np.arange(4), 10)
    for bad in (0.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            label_mask(labels, bad)


def test_mask_locality_detects_clumping():
    """A filter following cluster structure must score above a scattered one."""
    data = make_clusters(n=1200, dim=16, n_clusters=8, seed=0)
    clumped = label_mask(data.cluster_ids, 0.25, seed=0)
    rng = np.random.default_rng(0)
    scattered = label_mask(rng.permutation(data.cluster_ids), 0.25, seed=0)

    assert mask_locality(data.vectors, clumped, sample=400) > 2.0
    assert 0.7 < mask_locality(data.vectors, scattered, sample=400) < 1.3


def test_mask_locality_of_everything_is_one():
    data = make_clusters(n=400, dim=8, n_clusters=4, seed=0)
    everything = np.ones(data.n, dtype=bool)
    assert mask_locality(data.vectors, everything, sample=200) == pytest.approx(1.0)


@has_data
def test_load_fashion_mnist_shape_and_labels():
    data = load_fashion_mnist(DATA_DIR, limit=None, n_queries=50)
    assert data.vectors.shape == (60000, 784)
    assert data.vectors.dtype == np.float32
    assert data.queries.shape == (50, 784)
    assert 0.0 <= data.vectors.min() and data.vectors.max() <= 1.0
    # ten balanced classes, exactly as Zalando ships it
    counts = np.bincount(data.cluster_ids)
    assert len(FASHION_MNIST_CLASSES) == 10
    np.testing.assert_array_equal(counts, np.full(10, 6000))


@has_data
def test_load_fashion_mnist_subsample_keeps_balance():
    data = load_fashion_mnist(DATA_DIR, limit=5000, n_queries=10, seed=0)
    assert data.vectors.shape == (5000, 784)
    counts = np.bincount(data.cluster_ids, minlength=10)
    # random subsampling, so allow slack -- but it must not be a biased prefix
    assert counts.min() > 350, counts


@has_data
def test_fashion_mnist_labels_are_really_correlated_with_geometry():
    """The premise of the whole real-label experiment, asserted directly."""
    data = load_fashion_mnist(DATA_DIR, limit=6000, n_queries=10, seed=0)
    rng = np.random.default_rng(0)
    real = label_mask(data.cluster_ids, 0.1, seed=0)
    shuffled = label_mask(rng.permutation(data.cluster_ids), 0.1, seed=0)

    assert real.sum() == shuffled.sum()
    assert mask_locality(data.vectors, real, sample=500) > 3.0
    assert mask_locality(data.vectors, shuffled, sample=500) < 1.5


def test_missing_fashion_mnist_raises_helpfully(tmp_path):
    with pytest.raises(FileNotFoundError, match="fetch_data"):
        load_fashion_mnist(str(tmp_path))
