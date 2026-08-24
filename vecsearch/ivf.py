"""Inverted file index: partition the space, then only open the nearest cells.

Build once with k-means, bucket every vector into the cell of its closest
centroid, and at query time scan only the ``n_probe`` cells whose centroids sit
nearest the query. Cost falls roughly by ``n_list / n_probe``; recall falls
whenever a true neighbour lives in a cell you did not open, which is most
likely when the query lands near a cell boundary.
"""

from __future__ import annotations

import time

import numpy as np

from . import distance
from .base import Index, SearchResult, top_k
from .kmeans import assign, kmeans


class IVFIndex(Index):
    """Inverted file index over k-means cells.

    Args:
        n_list: number of cells to partition the space into.
        n_probe: default number of cells to scan per query.
        n_iter: k-means iterations at build time.
        metric: one of ``l2``, ``ip``, ``cosine``.
        seed: makes the clustering reproducible.
    """

    def __init__(self, n_list: int = 64, n_probe: int = 8, n_iter: int = 25,
                 metric: str = distance.L2, seed: int = 0) -> None:
        super().__init__(metric=metric)
        if n_list < 1:
            raise ValueError("n_list must be at least 1")
        self.n_list = n_list
        self.n_probe = n_probe
        self.n_iter = n_iter
        self.seed = seed
        self.centroids: np.ndarray | None = None
        self.lists: list[np.ndarray] = []

    def add(self, vectors: np.ndarray) -> "IVFIndex":
        started = time.perf_counter()
        self._store(vectors)

        result = kmeans(self._vectors, self.n_list, n_iter=self.n_iter, seed=self.seed)
        self.centroids = result.centroids
        k = self.centroids.shape[0]

        order = np.argsort(result.assignments, kind="stable")
        boundaries = np.searchsorted(result.assignments[order], np.arange(k + 1))
        self.lists = [
            order[boundaries[i]:boundaries[i + 1]].astype(np.int64) for i in range(k)
        ]

        self.build_stats.n_vectors = self.size
        self.build_stats.seconds += time.perf_counter() - started
        self.build_stats.extra.update(
            n_list=k, inertia=result.inertia, kmeans_iter=result.n_iter,
            mean_list_len=float(np.mean([len(x) for x in self.lists])),
        )
        return self

    def search(self, query: np.ndarray, k: int = 10, n_probe: int | None = None,
               mask: np.ndarray | None = None, strategy: str = "pre",
               **_) -> SearchResult:
        """Search the ``n_probe`` nearest cells.

        ``strategy`` controls how ``mask`` is applied:
          - ``pre``  drop non-matching vectors before ranking (accurate)
          - ``post`` rank everything, then drop non-matching (fast, lossy)
        """
        if self.centroids is None:
            raise RuntimeError("index is empty; call add() first")

        q = self._prepare_query(query)
        self._counter.reset()
        probe = self.n_probe if n_probe is None else n_probe
        probe = max(1, min(probe, self.centroids.shape[0]))

        # Cheap coarse step: distances to centroids only.
        centroid_d = distance.to_many(q, self.centroids, self.metric)
        cells = np.argpartition(centroid_d, probe - 1)[:probe]

        candidates = np.concatenate([self.lists[c] for c in cells]) if probe else np.empty(0, np.int64)
        if candidates.size == 0:
            return SearchResult(np.empty(0, np.int32), np.empty(0, np.float32),
                                self._counter.count, 0)

        n_visited = int(candidates.size)
        if mask is not None and strategy == "pre":
            candidates = candidates[np.asarray(mask, dtype=bool)[candidates]]
            if candidates.size == 0:
                return SearchResult(np.empty(0, np.int32), np.empty(0, np.float32),
                                    self._counter.count, n_visited)

        dists = self._distances_to(q, candidates)

        if mask is not None and strategy == "post":
            # Rank first, filter after -- recall degrades as the filter narrows.
            labels, best = top_k(dists, candidates, max(k * 4, k))
            keep = np.asarray(mask, dtype=bool)[labels]
            labels, best = labels[keep][:k], best[keep][:k]
        else:
            labels, best = top_k(dists, candidates, k)

        return SearchResult(
            labels=labels.astype(np.int32),
            distances=distance.present(best, self.metric),
            n_distances=self._counter.count,
            n_visited=n_visited,
        )
