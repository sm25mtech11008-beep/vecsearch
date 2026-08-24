"""Hierarchical Navigable Small World graphs (Malkov & Yashunin, 2016).

The structure is a skip list applied to geometry. Each vector is assigned a
random level from an exponential distribution, so a handful of points land on
sparse upper layers while everything sits on layer 0. A search starts at the
top, walks greedily toward the query using long-range links, drops a layer, and
repeats -- the upper layers act as express lanes, and the dense bottom layer
does the fine-grained work.

Two details do most of the heavy lifting:

*Two heaps.* The frontier is a min-heap ordered by distance (always expand the
most promising candidate next) and the result set is a max-heap of size ``ef``
(so the worst kept result is available in O(1) to prune against). Python's
``heapq`` is a min-heap, so the result set stores negated distances.

*Neighbour selection.* Keeping a node's ``M`` closest neighbours produces a
graph that is densely connected locally and disconnected globally. The
heuristic in :meth:`HNSWIndex._select_neighbors` instead keeps a *diverse* set:
a candidate is rejected when it is closer to an already-selected neighbour than
to the node itself. That is what preserves the long-range links the search
depends on.
"""

from __future__ import annotations

import heapq
import math
import time

import numpy as np

from . import distance
from .base import Index, SearchResult

_MAX_LEVEL = 31


class HNSWIndex(Index):
    """Graph-based approximate nearest neighbour index.

    Args:
        m: number of bidirectional links created per node per layer. Layer 0
            allows ``2 * m`` to absorb the extra connectivity it accumulates.
        ef_construction: beam width used while inserting. Higher builds a
            better graph, more slowly.
        ef_search: default beam width at query time. This is the recall dial.
        metric: one of ``l2``, ``ip``, ``cosine``.
        seed: makes level assignment (and therefore the graph) reproducible.
    """

    def __init__(self, m: int = 16, ef_construction: int = 100, ef_search: int = 64,
                 metric: str = distance.L2, seed: int = 0) -> None:
        super().__init__(metric=metric)
        if m < 2:
            raise ValueError("m must be at least 2")
        self.m = m
        self.m0 = m * 2
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.seed = seed

        self._level_scale = 1.0 / math.log(m)
        self._graph: list[dict[int, list[int]]] = []
        self._levels: list[int] = []
        self._entry_point: int | None = None
        self._max_level = -1
        self._rng = np.random.default_rng(seed)

    # -- build -----------------------------------------------------------

    def add(self, vectors: np.ndarray) -> "HNSWIndex":
        started = time.perf_counter()
        first_new = self.size
        self._store(vectors)
        for node in range(first_new, self.size):
            self._insert(node)
        self.build_stats.n_vectors = self.size
        self.build_stats.n_distances = self._counter.count
        self.build_stats.seconds += time.perf_counter() - started
        self.build_stats.extra.update(
            max_level=self._max_level,
            layer_sizes=[len(layer) for layer in self._graph],
            mean_degree=self._mean_degree(),
        )
        return self

    def _random_level(self) -> int:
        # floor(-ln(U) * mL) -- the exponential decay that makes upper layers rare.
        uniform = float(self._rng.random())
        level = int(-math.log(max(uniform, 1e-12)) * self._level_scale)
        return min(level, _MAX_LEVEL)

    def _insert(self, node: int) -> None:
        level = self._random_level()
        self._levels.append(level)

        while len(self._graph) <= level:
            self._graph.append({})
        for lv in range(level + 1):
            self._graph[lv].setdefault(node, [])

        if self._entry_point is None:
            self._entry_point, self._max_level = node, level
            return

        query = self._vectors[node]
        entry = [self._entry_point]

        # Phase 1: greedy descent through layers above this node's own level.
        for lv in range(self._max_level, level, -1):
            found = self._search_layer(query, entry, ef=1, level=lv)
            if found:
                entry = [found[0][1]]

        # Phase 2: on each layer the node belongs to, connect it in.
        for lv in range(min(level, self._max_level), -1, -1):
            found = self._search_layer(query, entry, ef=self.ef_construction, level=lv)
            candidates = [(d, i) for d, i in found if i != node]
            neighbours = self._select_neighbors(candidates, self.m)
            self._graph[lv][node] = list(neighbours)

            capacity = self.m0 if lv == 0 else self.m
            for neighbour in neighbours:
                links = self._graph[lv].setdefault(neighbour, [])
                if node not in links:
                    links.append(node)
                if len(links) > capacity:
                    # Re-run the heuristic rather than truncating by distance,
                    # so pruning preserves diversity too.
                    back = self._distances_to(self._vectors[neighbour], links)
                    self._graph[lv][neighbour] = self._select_neighbors(
                        list(zip(back.tolist(), links)), capacity
                    )
            if found:
                entry = [i for _, i in found]

        if level > self._max_level:
            self._max_level, self._entry_point = level, node

    def _select_neighbors(self, candidates: list[tuple[float, int]], m: int) -> list[int]:
        """Diversity-preserving pruning (Algorithm 4 in the paper).

        ``candidates`` is a list of ``(distance_to_base, id)``. A candidate is
        kept only if no already-selected neighbour sits closer to it than the
        base does -- rejecting candidates that are effectively "behind" a link
        we already have, and keeping the ones that reach somewhere new.

        Implementation note: this is the hot path of index construction -- a
        profile of a naive version showed it accounting for 77% of build time,
        because the obvious form issues one tiny NumPy call per
        candidate/neighbour comparison and is dominated entirely by call
        overhead. Computing the whole candidate-to-candidate distance matrix
        up front turns those thousands of calls into a single BLAS matrix
        product, after which the selection loop only reads memory. It performs
        more arithmetic and is roughly an order of magnitude faster.
        """
        if not candidates:
            return []

        ordered = sorted(candidates)
        if len(ordered) <= m:
            return [node for _, node in ordered]

        count = len(ordered)
        ids = np.fromiter((node for _, node in ordered), dtype=np.int64, count=count)
        to_base = np.fromiter((d for d, _ in ordered), dtype=np.float32, count=count)
        vectors = self._vectors[ids]

        self._counter.add(count * count)
        pairwise = distance.matrix(vectors, vectors, self.metric)

        # closest[i] = distance from candidate i to its nearest selected neighbour
        closest = np.full(count, np.inf, dtype=np.float32)
        picked: list[int] = []

        for position in range(count):
            if len(picked) >= m:
                break
            if closest[position] < to_base[position]:
                continue  # an existing link already reaches this region
            picked.append(position)
            np.minimum(closest, pairwise[position], out=closest)

        # If the heuristic was too strict, top up with the nearest leftovers so
        # the node never ends up under-connected.
        if len(picked) < m:
            chosen = set(picked)
            for position in range(count):
                if len(picked) >= m:
                    break
                if position not in chosen:
                    picked.append(position)
                    chosen.add(position)

        return [int(ids[position]) for position in picked]

    def _mean_degree(self) -> float:
        if not self._graph:
            return 0.0
        total = sum(len(links) for links in self._graph[0].values())
        return total / max(1, len(self._graph[0]))

    # -- search ----------------------------------------------------------

    def _search_layer(self, query: np.ndarray, entry_points: list[int], ef: int,
                      level: int, mask: np.ndarray | None = None,
                      budget: float = math.inf) -> list[tuple[float, int]]:
        """Beam search within one layer.

        Returns ``(distance, id)`` pairs sorted ascending. When ``mask`` is
        given, only matching nodes are *collected*, but the walk still expands
        through non-matching ones -- that connectivity is the whole point of
        predicate-aware traversal.
        """
        graph = self._graph[level]
        entry_points = [e for e in entry_points if e in graph]
        if not entry_points:
            return []

        visited = set(entry_points)
        entry_dists = self._distances_to(query, entry_points)

        frontier: list[tuple[float, int]] = []   # min-heap by distance
        results: list[tuple[float, int]] = []    # max-heap (negated distance)

        for node, dist in zip(entry_points, entry_dists.tolist()):
            heapq.heappush(frontier, (dist, node))
            if mask is None or mask[node]:
                heapq.heappush(results, (-dist, node))

        seen = len(entry_points)

        while frontier:
            dist_c, current = heapq.heappop(frontier)

            # Nothing further out can improve a full result set.
            if len(results) >= ef and dist_c > -results[0][0]:
                break
            if seen > budget:
                break

            neighbours = [n for n in graph.get(current, ()) if n not in visited]
            if not neighbours:
                continue
            visited.update(neighbours)
            seen += len(neighbours)

            dists = self._distances_to(query, neighbours)
            for node, dist in zip(neighbours, dists.tolist()):
                worst = -results[0][0] if results else math.inf
                if len(results) < ef or dist < worst:
                    heapq.heappush(frontier, (dist, node))
                    if mask is None or mask[node]:
                        heapq.heappush(results, (-dist, node))
                        while len(results) > ef:
                            heapq.heappop(results)

        return sorted((-neg, node) for neg, node in results)

    def _descend(self, query: np.ndarray) -> list[int]:
        """Greedy walk from the entry point down to (but not including) layer 0."""
        entry = [self._entry_point]
        for lv in range(self._max_level, 0, -1):
            found = self._search_layer(query, entry, ef=1, level=lv)
            if found:
                entry = [found[0][1]]
        return entry

    def search(self, query: np.ndarray, k: int = 10, ef: int | None = None,
               mask: np.ndarray | None = None, strategy: str = "aware",
               budget: int | None = None, oversample: int = 4,
               **_) -> SearchResult:
        """Return the approximate k nearest neighbours.

        ``strategy`` only matters when ``mask`` is supplied:

        ``post``
            Search as though the filter did not exist, then discard
            non-matching results. Fast, and its recall collapses as the filter
            narrows, because the walk never visits the matching region.
        ``aware``
            Expand through non-matching nodes but collect only matches, capped
            by ``budget`` visits. Holds recall at low selectivity for more work.
        """
        if self._entry_point is None:
            raise RuntimeError("index is empty; call add() first")

        q = self._prepare_query(query)
        self._counter.reset()
        ef = max(ef if ef is not None else self.ef_search, k)

        if mask is not None:
            mask = np.asarray(mask, dtype=bool)
            if mask.shape[0] != self.size:
                raise ValueError(
                    f"mask has {mask.shape[0]} entries but index holds {self.size} vectors"
                )

        entry = self._descend(q)

        if mask is None:
            found = self._search_layer(q, entry, ef=ef, level=0)
        elif strategy == "post":
            found = self._search_layer(q, entry, ef=max(ef, k * oversample), level=0)
            found = [(d, i) for d, i in found if mask[i]]
        elif strategy == "aware":
            cap = budget if budget is not None else ef * 32
            found = self._search_layer(q, entry, ef=ef, level=0, mask=mask, budget=cap)
        else:
            raise ValueError(
                f"unknown strategy {strategy!r}; expected 'post' or 'aware' "
                "(use BruteForceIndex for exhaustive pre-filtering)"
            )

        found = found[:k]
        labels = np.array([i for _, i in found], dtype=np.int32)
        dists = np.array([d for d, _ in found], dtype=np.float32)
        return SearchResult(
            labels=labels,
            distances=distance.present(dists, self.metric),
            n_distances=self._counter.count,
            n_visited=self._counter.count,
        )
