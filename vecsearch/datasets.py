"""Datasets and filter attributes.

Synthetic clustered data is the default because it is instant and the cluster
structure is known, which is what makes the correlation knob below meaningful.
Loaders for the standard SIFT ``.fvecs`` format are included for when real
vectors are wanted.

The correlation knob matters more than it looks. Most filtered-ANN papers
attach *random* attributes to their vectors, which makes every filter uniformly
scattered through the space. Real metadata is not like that -- photos tagged
"beach" cluster together in embedding space -- and how tightly an attribute
tracks vector geometry turns out to change which search strategy wins.
"""

from __future__ import annotations

import gzip
import os
from dataclasses import dataclass

import numpy as np


@dataclass
class Dataset:
    vectors: np.ndarray          # (n, d) float32
    queries: np.ndarray          # (n_queries, d) float32
    cluster_ids: np.ndarray      # (n,) int32 -- which blob each vector came from
    name: str = "synthetic"

    @property
    def n(self) -> int:
        return int(self.vectors.shape[0])

    @property
    def dim(self) -> int:
        return int(self.vectors.shape[1])

    def __repr__(self) -> str:
        return (f"Dataset({self.name!r}, n={self.n}, dim={self.dim}, "
                f"queries={self.queries.shape[0]})")


def make_clusters(n: int = 20_000, dim: int = 64, n_clusters: int = 16,
                  n_queries: int = 200, spread: float = 0.28,
                  seed: int = 0, name: str = "synthetic") -> Dataset:
    """Gaussian blobs in ``dim`` dimensions.

    ``spread`` sets cluster radius relative to the spacing between centres;
    raise it to blur the clusters together and make the problem harder.
    """
    rng = np.random.default_rng(seed)
    centres = rng.normal(0.0, 1.0, size=(n_clusters, dim)).astype(np.float32)

    cluster_ids = rng.integers(0, n_clusters, size=n).astype(np.int32)
    vectors = centres[cluster_ids] + rng.normal(0.0, spread, size=(n, dim)).astype(np.float32)

    q_clusters = rng.integers(0, n_clusters, size=n_queries)
    queries = centres[q_clusters] + rng.normal(0.0, spread, size=(n_queries, dim)).astype(np.float32)

    return Dataset(vectors=vectors.astype(np.float32),
                   queries=queries.astype(np.float32),
                   cluster_ids=cluster_ids, name=name)


def make_uniform(n: int = 20_000, dim: int = 128, n_queries: int = 200,
                 n_pseudo_clusters: int = 16, seed: int = 0,
                 name: str = "uniform") -> Dataset:
    """Unstructured Gaussian noise -- the hard case for a graph index.

    With no cluster structure to exploit, greedy traversal has nothing to
    navigate by and recall degrades sharply as the beam narrows. This is where
    the accuracy/cost tradeoff is actually visible; on well-separated clusters
    at small n, HNSW reaches perfect recall at almost any setting and the
    curve looks deceptively flat.

    ``cluster_ids`` are assigned by k-means after the fact so the filter
    correlation knob still works.
    """
    rng = np.random.default_rng(seed)
    vectors = rng.normal(0.0, 1.0, size=(n, dim)).astype(np.float32)
    queries = rng.normal(0.0, 1.0, size=(n_queries, dim)).astype(np.float32)

    from .kmeans import kmeans
    labels = kmeans(vectors, k=min(n_pseudo_clusters, n), n_iter=12, seed=seed).assignments

    return Dataset(vectors=vectors, queries=queries,
                   cluster_ids=labels.astype(np.int32), name=name)


def attribute_mask(cluster_ids: np.ndarray, selectivity: float,
                   correlation: float = 0.0, seed: int = 0) -> np.ndarray:
    """A boolean filter selecting ``selectivity`` of the points.

    ``correlation`` interpolates between two regimes:

    - ``0.0`` -- matches are scattered uniformly at random through the space.
    - ``1.0`` -- matches follow cluster structure, so the filter selects whole
      regions and leaves others empty.

    Each point is scored as a blend of a per-cluster bias and per-point noise;
    the lowest-scoring ``selectivity * n`` points are selected. Blending scores
    rather than mixing two sampling schemes means the requested selectivity is
    hit exactly at every correlation level, so sweeps stay comparable.
    """
    if not 0.0 < selectivity <= 1.0:
        raise ValueError("selectivity must be in (0, 1]")
    correlation = float(np.clip(correlation, 0.0, 1.0))

    rng = np.random.default_rng(seed)
    cluster_ids = np.asarray(cluster_ids)
    n = cluster_ids.shape[0]

    cluster_bias = rng.random(int(cluster_ids.max()) + 1)
    scores = correlation * cluster_bias[cluster_ids] + (1.0 - correlation) * rng.random(n)

    take = max(1, int(round(selectivity * n)))
    chosen = np.argpartition(scores, take - 1)[:take]

    mask = np.zeros(n, dtype=bool)
    mask[chosen] = True
    return mask


def label_mask(labels: np.ndarray, selectivity: float, seed: int = 0) -> np.ndarray:
    """A filter built out of *real* class labels.

    Whole classes are taken in a random order until the quota is met, then a
    random slice of the boundary class tops it up so the requested selectivity
    is hit exactly.

    This is the real-metadata analogue of ``attribute_mask(..., correlation=1)``:
    the selected set is a union of genuine semantic categories, so whatever
    correlation exists between the attribute and vector geometry is the
    dataset's own rather than a number dialled in by hand. Pair it with the
    same call over shuffled labels to get a control that holds selectivity and
    class sizes fixed while destroying the link to geometry.
    """
    if not 0.0 < selectivity <= 1.0:
        raise ValueError("selectivity must be in (0, 1]")

    labels = np.asarray(labels)
    n = labels.shape[0]
    rng = np.random.default_rng(seed)
    remaining = max(1, int(round(selectivity * n)))

    mask = np.zeros(n, dtype=bool)
    for cls in rng.permutation(np.unique(labels)):
        if remaining <= 0:
            break
        members = np.flatnonzero(labels == cls)
        if members.size <= remaining:
            mask[members] = True
            remaining -= members.size
        else:
            mask[rng.choice(members, size=remaining, replace=False)] = True
            remaining = 0
    return mask


def read_idx(path: str) -> np.ndarray:
    """Read an IDX file (the MNIST / Fashion-MNIST format), gzipped or not.

    Layout is a big-endian header -- a 4-byte magic encoding the element dtype
    and the number of dimensions, then one int32 per dimension -- followed by
    the raw data.
    """
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rb") as handle:
        raw = handle.read()

    magic = int.from_bytes(raw[:4], "big")
    dtype_byte, n_dims = (magic >> 8) & 0xFF, magic & 0xFF
    if magic >> 16:
        raise ValueError(f"{path} is not an IDX file (magic {magic:#010x})")
    if dtype_byte != 0x08:
        raise ValueError(
            f"{path}: only uint8 IDX data is supported (dtype {dtype_byte:#04x})")

    shape = [int.from_bytes(raw[4 + 4 * i:8 + 4 * i], "big") for i in range(n_dims)]
    payload = np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * n_dims)

    expected = int(np.prod(shape))
    if payload.size != expected:
        raise ValueError(f"{path}: expected {expected} bytes of data, found {payload.size}")
    return payload.reshape(shape)


FASHION_MNIST_CLASSES = ("T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
                         "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot")


def load_fashion_mnist(directory: str = "data/fashion-mnist", limit: int | None = None,
                       n_queries: int | None = 100, seed: int = 0) -> Dataset:
    """Load Fashion-MNIST as 784-d vectors with their real class labels.

    A standard ``ann-benchmarks`` dataset (``fashion-mnist-784-euclidean``)
    that, unlike SIFT or GloVe, ships a real semantic label per vector. That is
    what makes a genuine correlated-filter experiment possible: the label is
    real metadata that is really correlated with vector geometry, so the
    correlation does not have to be synthesised.

    ``cluster_ids`` carries the class label, so it drops straight into
    :func:`label_mask` and :func:`attribute_mask`. Pixels are scaled to
    ``[0, 1]``; ``limit`` subsamples the 60,000 training vectors at random,
    which keeps class balance rather than taking a biased prefix.

    Run ``python scripts/fetch_data.py fashion-mnist`` to download it.
    """
    paths = {name: os.path.join(directory, filename) for name, filename in (
        ("vectors", "train-images-idx3-ubyte.gz"),
        ("labels", "train-labels-idx1-ubyte.gz"),
        ("queries", "t10k-images-idx3-ubyte.gz"),
    )}
    for path in paths.values():
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{path} not found. Run: python scripts/fetch_data.py fashion-mnist"
            )

    vectors = read_idx(paths["vectors"]).reshape(-1, 784).astype(np.float32) / 255.0
    labels = read_idx(paths["labels"]).astype(np.int32)
    queries = read_idx(paths["queries"]).reshape(-1, 784).astype(np.float32) / 255.0

    if vectors.shape[0] != labels.shape[0]:
        raise ValueError(f"{vectors.shape[0]} vectors but {labels.shape[0]} labels")

    rng = np.random.default_rng(seed)
    if limit is not None and limit < vectors.shape[0]:
        keep = rng.choice(vectors.shape[0], size=limit, replace=False)
        vectors, labels = vectors[keep], labels[keep]
    if n_queries is not None and n_queries < queries.shape[0]:
        queries = queries[rng.choice(queries.shape[0], size=n_queries, replace=False)]

    return Dataset(vectors=vectors, queries=queries, cluster_ids=labels,
                   name="fashion-mnist")


def read_fvecs(path: str) -> np.ndarray:
    """Read the ``.fvecs`` format used by the SIFT/GIST benchmarks.

    Layout is a flat stream of records, each ``<int32 dim><float32 * dim>``.
    """
    raw = np.fromfile(path, dtype=np.int32)
    if raw.size == 0:
        raise ValueError(f"{path} is empty")
    dim = int(raw[0])
    if dim <= 0 or raw.size % (dim + 1) != 0:
        raise ValueError(f"{path} is not a valid .fvecs file (dim={dim})")
    return raw.reshape(-1, dim + 1)[:, 1:].view(np.float32).astype(np.float32)


def read_ivecs(path: str) -> np.ndarray:
    """Read the ``.ivecs`` format (ground-truth neighbour ids)."""
    raw = np.fromfile(path, dtype=np.int32)
    dim = int(raw[0])
    return raw.reshape(-1, dim + 1)[:, 1:].astype(np.int32)


def load_sift(directory: str, limit: int | None = None,
              n_queries: int | None = None) -> Dataset:
    """Load a SIFT dataset directory (``sift_base.fvecs``, ``sift_query.fvecs``).

    Download from http://corpus-texmex.irisa.fr/ -- ANN_SIFT1M is the usual
    choice. ``limit`` truncates the base set, which is how you keep a laptop
    responsive while still working with real vectors.
    """
    base_path = os.path.join(directory, "sift_base.fvecs")
    query_path = os.path.join(directory, "sift_query.fvecs")
    for path in (base_path, query_path):
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{path} not found. Download ANN_SIFT1M from "
                "http://corpus-texmex.irisa.fr/ and extract it into this directory."
            )

    vectors = read_fvecs(base_path)
    queries = read_fvecs(query_path)
    if limit is not None:
        vectors = vectors[:limit]
    if n_queries is not None:
        queries = queries[:n_queries]

    # Real SIFT has no cluster labels; derive coarse ones so the correlation
    # knob still works on it.
    from .kmeans import kmeans
    labels = kmeans(vectors, k=min(32, len(vectors)), n_iter=12, seed=0).assignments

    return Dataset(vectors=vectors, queries=queries,
                   cluster_ids=labels.astype(np.int32), name="sift")
