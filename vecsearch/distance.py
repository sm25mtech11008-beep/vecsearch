"""Distance kernels and the counter that keeps benchmarks honest.

Every index reports how many *vector comparisons* it performed to answer a
query. That number, not wall-clock time, is what separates an algorithmic win
from a faster machine -- so it is tracked at the one place distances are
actually computed.

All kernels return values where *smaller means closer*:

    l2      squared Euclidean distance (monotone in true L2, cheaper)
    ip      negative inner product
    cosine  negative inner product on unit-normalised vectors
"""

from __future__ import annotations

import numpy as np

L2 = "l2"
IP = "ip"
COSINE = "cosine"
METRICS = (L2, IP, COSINE)


def check_metric(metric: str) -> str:
    if metric not in METRICS:
        raise ValueError(f"unknown metric {metric!r}; expected one of {METRICS}")
    return metric


def prepare(vectors: np.ndarray, metric: str) -> np.ndarray:
    """Return vectors in the form the metric expects (float32, unit norm for cosine)."""
    check_metric(metric)
    out = np.ascontiguousarray(vectors, dtype=np.float32)
    if metric == COSINE:
        norms = np.linalg.norm(out, axis=-1, keepdims=True)
        np.maximum(norms, 1e-12, out=norms)
        out = out / norms
    return out


def to_many(query: np.ndarray, targets: np.ndarray, metric: str) -> np.ndarray:
    """Distance from one query (d,) to many targets (m, d) -> (m,)."""
    if metric == L2:
        diff = targets - query
        return np.einsum("ij,ij->i", diff, diff)
    return -(targets @ query)


def matrix(queries: np.ndarray, targets: np.ndarray, metric: str,
           chunk: int = 2048) -> np.ndarray:
    """Full (n_queries, n_targets) distance matrix, computed in row chunks.

    Chunking keeps peak memory at ``chunk * n_targets`` floats rather than the
    whole product, which matters once the dataset passes a few hundred thousand
    rows.
    """
    n_q = queries.shape[0]
    out = np.empty((n_q, targets.shape[0]), dtype=np.float32)
    if metric == L2:
        t_sq = np.einsum("ij,ij->i", targets, targets)
        for start in range(0, n_q, chunk):
            end = min(start + chunk, n_q)
            block = queries[start:end]
            q_sq = np.einsum("ij,ij->i", block, block)
            out[start:end] = q_sq[:, None] - 2.0 * (block @ targets.T) + t_sq[None, :]
        np.maximum(out, 0.0, out=out)
    else:
        for start in range(0, n_q, chunk):
            end = min(start + chunk, n_q)
            out[start:end] = -(queries[start:end] @ targets.T)
    return out


def present(distances: np.ndarray, metric: str) -> np.ndarray:
    """Convert internal distances to the values a caller expects to see."""
    if metric == L2:
        return np.sqrt(np.maximum(distances, 0.0))
    return distances


class DistanceCounter:
    """Counts vector comparisons. Reset before each query, read after."""

    __slots__ = ("count",)

    def __init__(self) -> None:
        self.count = 0

    def reset(self) -> None:
        self.count = 0

    def add(self, n: int) -> None:
        self.count += n

    def __int__(self) -> int:
        return self.count

    def __repr__(self) -> str:
        return f"DistanceCounter({self.count})"
