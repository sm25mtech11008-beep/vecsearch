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
