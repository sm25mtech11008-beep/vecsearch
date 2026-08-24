"""Lloyd's algorithm with k-means++ seeding.

Written out rather than pulled from scikit-learn because IVF's behaviour is
mostly determined by the quality of its partitioning -- if the clustering is a
black box, so is the index.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class KMeansResult:
    centroids: np.ndarray       # (k, d) float32
    assignments: np.ndarray     # (n,) int32
    inertia: float              # sum of squared distances to assigned centroid
    n_iter: int


def assign(vectors: np.ndarray, centroids: np.ndarray,
           chunk: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    """Nearest centroid for every vector, plus the squared distance to it.

    Expands ||x - c||^2 as ||x||^2 - 2x.c + ||c||^2 so the work becomes one
    matrix product per chunk instead of an explicit loop.
    """
    n = vectors.shape[0]
    out = np.empty(n, dtype=np.int32)
    best = np.empty(n, dtype=np.float32)
    c_sq = np.einsum("ij,ij->i", centroids, centroids)

    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        block = vectors[start:end]
        d = -2.0 * (block @ centroids.T) + c_sq[None, :]
        d += np.einsum("ij,ij->i", block, block)[:, None]
        idx = d.argmin(axis=1)
        out[start:end] = idx
        best[start:end] = np.maximum(d[np.arange(end - start), idx], 0.0)

    return out, best


def _kmeans_plus_plus(vectors: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Seed centroids far apart, sampling each new one proportional to D^2."""
    n, d = vectors.shape
    centroids = np.empty((k, d), dtype=np.float32)
    centroids[0] = vectors[rng.integers(n)]

    closest = np.einsum("ij,ij->i", vectors - centroids[0], vectors - centroids[0])
    for j in range(1, k):
        total = float(closest.sum())
        if total <= 0.0:
            centroids[j] = vectors[rng.integers(n)]
        else:
            centroids[j] = vectors[rng.choice(n, p=closest / total)]
        diff = vectors - centroids[j]
        closest = np.minimum(closest, np.einsum("ij,ij->i", diff, diff))
    return centroids


def kmeans(vectors: np.ndarray, k: int, n_iter: int = 25, seed: int = 0,
           tol: float = 1e-5) -> KMeansResult:
    """Cluster ``vectors`` into ``k`` groups.

    Empty clusters are re-seeded onto the point currently furthest from its own
    centroid, which is what keeps IVF from silently degrading to fewer lists
    than requested.
    """
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    n = vectors.shape[0]
    if k < 1:
        raise ValueError("k must be at least 1")
    k = min(k, n)

    rng = np.random.default_rng(seed)
    centroids = _kmeans_plus_plus(vectors, k, rng)

    assignments, sq = assign(vectors, centroids)
    inertia = float(sq.sum())
    iterations = 0

    for iterations in range(1, n_iter + 1):
        counts = np.bincount(assignments, minlength=k)
        updated = np.zeros_like(centroids)
        np.add.at(updated, assignments, vectors)

        non_empty = counts > 0
        updated[non_empty] /= counts[non_empty][:, None]

        if not non_empty.all():
            # Re-seed each empty cluster onto the worst-served point.
            order = np.argsort(-sq)
            for slot, cluster in enumerate(np.flatnonzero(~non_empty)):
                updated[cluster] = vectors[order[slot % n]]

        centroids = updated
        assignments, sq = assign(vectors, centroids)
        new_inertia = float(sq.sum())

        if abs(inertia - new_inertia) <= tol * max(inertia, 1e-12):
            inertia = new_inertia
            break
        inertia = new_inertia

    return KMeansResult(centroids=centroids, assignments=assignments,
                        inertia=inertia, n_iter=iterations)
