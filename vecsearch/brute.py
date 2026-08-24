"""Exact search by exhaustive scan.

Slow by construction, and that is the point: it defines ground truth for every
recall measurement, and it is the baseline the approximate indexes have to beat
in the same language, on the same machine.
"""

from __future__ import annotations

import time

import numpy as np

from . import distance
from .base import Index, SearchResult, top_k


class BruteForceIndex(Index):
    """Compares the query against every vector (optionally, every *matching* one)."""

    def add(self, vectors: np.ndarray) -> "BruteForceIndex":
        started = time.perf_counter()
        self._store(vectors)
        self.build_stats.n_vectors = self.size
        self.build_stats.seconds += time.perf_counter() - started
        return self

    def search(self, query: np.ndarray, k: int = 10,
               mask: np.ndarray | None = None, **_) -> SearchResult:
        q = self._prepare_query(query)
        self._counter.reset()

        if mask is None:
            ids = np.arange(self.size, dtype=np.int64)
        else:
            ids = np.flatnonzero(np.asarray(mask, dtype=bool))
            if ids.size == 0:
                return SearchResult(
                    np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32), 0, 0
                )

        dists = self._distances_to(q, ids)
        labels, best = top_k(dists, ids, k)
        return SearchResult(
            labels=labels,
            distances=distance.present(best, self.metric),
            n_distances=self._counter.count,
            n_visited=int(ids.size),
        )

    def search_batch(self, queries: np.ndarray, k: int = 10,
                     mask: np.ndarray | None = None, **_) -> list[SearchResult]:
        """Vectorised batch path -- one matrix product instead of a Python loop."""
        queries = distance.prepare(np.asarray(queries), self.metric)
        if mask is None:
            ids = np.arange(self.size, dtype=np.int64)
        else:
            ids = np.flatnonzero(np.asarray(mask, dtype=bool))
        if ids.size == 0:
            empty = SearchResult(np.empty(0, np.int32), np.empty(0, np.float32), 0, 0)
            return [empty for _ in range(queries.shape[0])]

        block = distance.matrix(queries, self._vectors[ids], self.metric)
        out = []
        for row in block:
            labels, best = top_k(row, ids, k)
            out.append(
                SearchResult(
                    labels=labels,
                    distances=distance.present(best, self.metric),
                    n_distances=int(ids.size),
                    n_visited=int(ids.size),
                )
            )
        return out
