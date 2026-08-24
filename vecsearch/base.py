"""Shared index interface.

Every index in this package answers the same question -- *which k vectors are
closest to this query* -- and reports the same statistics, so the benchmark
harness can treat them interchangeably.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

from . import distance


@dataclass
class SearchResult:
    """One query's answer, plus what it cost to produce."""

    labels: np.ndarray          # (k,) int32 ids into the indexed set
    distances: np.ndarray       # (k,) float32, ascending
    n_distances: int = 0        # vector comparisons performed
    n_visited: int = 0          # nodes touched (graph indexes only)

    def __len__(self) -> int:
        return int(self.labels.shape[0])


@dataclass
class BuildStats:
    n_vectors: int = 0
    n_distances: int = 0
    seconds: float = 0.0
    extra: dict = field(default_factory=dict)


class Index(ABC):
    """Base class for every index.

    Subclasses store vectors through :meth:`_store` so that metric preparation
    (float32 conversion, cosine normalisation) happens in exactly one place.
    """

    def __init__(self, metric: str = distance.L2) -> None:
        self.metric = distance.check_metric(metric)
        self._vectors: np.ndarray | None = None
        self._counter = distance.DistanceCounter()
        self.build_stats = BuildStats()

    # -- storage ---------------------------------------------------------

    def _store(self, vectors: np.ndarray) -> np.ndarray:
        prepared = distance.prepare(vectors, self.metric)
        if prepared.ndim != 2:
            raise ValueError(f"expected a 2-D array of vectors, got shape {prepared.shape}")
        if self._vectors is None:
            self._vectors = prepared
        else:
            if prepared.shape[1] != self._vectors.shape[1]:
                raise ValueError(
                    f"dimension mismatch: index holds {self._vectors.shape[1]}-d "
                    f"vectors, got {prepared.shape[1]}-d"
                )
            self._vectors = np.vstack([self._vectors, prepared])
        return prepared

    def _prepare_query(self, query: np.ndarray) -> np.ndarray:
        q = distance.prepare(np.asarray(query).reshape(1, -1), self.metric)[0]
        if self._vectors is not None and q.shape[0] != self._vectors.shape[1]:
            raise ValueError(
                f"query is {q.shape[0]}-d but index holds {self._vectors.shape[1]}-d vectors"
            )
        return q

    def _distances_to(self, query: np.ndarray, ids) -> np.ndarray:
        """Distance from ``query`` to the given ids, counting the comparisons."""
        ids = np.asarray(ids, dtype=np.int64)
        if ids.size == 0:
            return np.empty(0, dtype=np.float32)
        self._counter.add(int(ids.size))
        return distance.to_many(query, self._vectors[ids], self.metric)

    # -- properties ------------------------------------------------------

    @property
    def size(self) -> int:
        return 0 if self._vectors is None else int(self._vectors.shape[0])

    @property
    def dim(self) -> int:
        return 0 if self._vectors is None else int(self._vectors.shape[1])

    @property
    def vectors(self) -> np.ndarray:
        if self._vectors is None:
            raise RuntimeError("index is empty; call add() first")
        return self._vectors

    # -- interface -------------------------------------------------------

    @abstractmethod
    def add(self, vectors: np.ndarray) -> "Index":
        """Index a batch of vectors. Returns self so calls can chain."""

    @abstractmethod
    def search(self, query: np.ndarray, k: int = 10, **kwargs) -> SearchResult:
        """Return the approximate k nearest neighbours of ``query``."""

    def search_batch(self, queries: np.ndarray, k: int = 10, **kwargs) -> list[SearchResult]:
        return [self.search(q, k=k, **kwargs) for q in np.asarray(queries)]

    def __len__(self) -> int:
        return self.size

    def __repr__(self) -> str:
        return f"{type(self).__name__}(n={self.size}, dim={self.dim}, metric={self.metric!r})"


def top_k(distances: np.ndarray, ids: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Smallest k distances and their ids, sorted ascending.

    Uses ``argpartition`` (linear) to isolate the k smallest before sorting only
    those, rather than sorting the whole array.
    """
    k = min(k, distances.shape[0])
    if k == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
    if k < distances.shape[0]:
        part = np.argpartition(distances, k - 1)[:k]
    else:
        part = np.arange(distances.shape[0])
    order = part[np.argsort(distances[part], kind="stable")]
    return ids[order].astype(np.int32), distances[order].astype(np.float32)
