"""The three ways to combine a predicate with a vector search.

Given "find the 10 nearest vectors *that also match this filter*", there are
three standard answers, and which one wins depends on how much of the dataset
the filter keeps:

``pre``
    Discard non-matching vectors, then scan the rest exhaustively. Perfect
    recall by construction; cost is proportional to how many vectors match, so
    it is excellent at 0.1% selectivity and hopeless at 50%.

``post``
    Run the ordinary graph search as though the filter did not exist, then drop
    non-matching results. Cost is flat, and recall collapses as the filter
    narrows -- the walk navigates to the true nearest neighbours, which are
    mostly the wrong category, and throws them away.

``aware``
    Walk the graph expanding *through* non-matching nodes to stay connected,
    but only collect matches. Holds recall far better than post-filtering at
    the cost of visiting more nodes.

The crossover between them is the interesting part, and it moves with both
selectivity and how strongly the filter attribute correlates with vector
geometry. Picking correctly per query, without knowing the true selectivity in
advance, is an open problem in the vector-database literature.
"""

from __future__ import annotations

import numpy as np

from .base import Index, SearchResult
from .brute import BruteForceIndex
from .hnsw import HNSWIndex
from .ivf import IVFIndex

STRATEGIES = ("pre", "post", "aware")


class FilteredSearcher:
    """Runs any of the three filter strategies over a shared set of vectors.

    Args:
        vectors: the indexed set, used for exhaustive pre-filtering.
        graph: an :class:`HNSWIndex` built over the same vectors, for the
            ``post`` and ``aware`` strategies.
        coarse: an optional :class:`IVFIndex` over the same vectors.
        metric: must match whatever the indexes were built with.
    """

    def __init__(self, vectors: np.ndarray, graph: HNSWIndex | None = None,
                 coarse: IVFIndex | None = None, metric: str = "l2") -> None:
        self.metric = metric
        self.graph = graph
        self.coarse = coarse
        self.exhaustive = BruteForceIndex(metric=metric).add(vectors)

    @classmethod
    def build(cls, vectors: np.ndarray, m: int = 16, ef_construction: int = 200,
              n_list: int = 64, metric: str = "l2", seed: int = 0,
              with_ivf: bool = True) -> "FilteredSearcher":
        """Build every index this searcher can use, over one set of vectors."""
        graph = HNSWIndex(m=m, ef_construction=ef_construction,
                          metric=metric, seed=seed).add(vectors)
        coarse = (IVFIndex(n_list=n_list, metric=metric, seed=seed).add(vectors)
                  if with_ivf else None)
        return cls(vectors, graph=graph, coarse=coarse, metric=metric)

    def search(self, query: np.ndarray, k: int = 10, mask: np.ndarray | None = None,
               strategy: str = "aware", **kwargs) -> SearchResult:
        if strategy not in STRATEGIES:
            raise ValueError(f"unknown strategy {strategy!r}; expected one of {STRATEGIES}")
        if mask is None:
            index: Index = self.graph or self.exhaustive
            return index.search(query, k=k, **kwargs)

        if strategy == "pre":
            return self.exhaustive.search(query, k=k, mask=mask)

        if self.graph is None:
            raise RuntimeError(f"strategy {strategy!r} needs an HNSW index; none was built")
        return self.graph.search(query, k=k, mask=mask, strategy=strategy, **kwargs)

    def search_batch(self, queries: np.ndarray, k: int = 10,
                     mask: np.ndarray | None = None, strategy: str = "aware",
                     **kwargs) -> list[SearchResult]:
        return [self.search(q, k=k, mask=mask, strategy=strategy, **kwargs)
                for q in np.asarray(queries)]


def selectivity_of(mask: np.ndarray) -> float:
    """Fraction of the dataset a filter keeps."""
    mask = np.asarray(mask, dtype=bool)
    return float(mask.sum()) / float(mask.size) if mask.size else 0.0
