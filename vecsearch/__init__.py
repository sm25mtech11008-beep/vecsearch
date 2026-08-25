"""vecsearch -- approximate nearest neighbour search, written from scratch.

Three indexes over the same interface, plus the harness needed to tell whether
any of them is actually working:

    >>> import numpy as np
    >>> from vecsearch import HNSWIndex, make_clusters, exact_neighbors, recall_at_k
    >>> data = make_clusters(n=5000, dim=32, seed=0)
    >>> index = HNSWIndex(m=16, ef_construction=200, seed=0).add(data.vectors)
    >>> truth = exact_neighbors(data.vectors, data.queries[:1], k=10)
    >>> result = index.search(data.queries[0], k=10, ef=64)
    >>> recall_at_k(result, truth[0]) >= 0.9
    True

Nothing here is fast in absolute terms -- it is Python. The point is that the
*algorithmic* win is real and measurable: HNSW touches a small fraction of the
vectors an exhaustive scan does, on the same data, in the same language.
"""

from __future__ import annotations

from .base import BuildStats, Index, SearchResult
from .brute import BruteForceIndex
from .datasets import (FASHION_MNIST_CLASSES, Dataset, attribute_mask,
                       label_mask, load_fashion_mnist, load_sift,
                       make_clusters, make_uniform, read_fvecs, read_idx,
                       read_ivecs)
from .distance import COSINE, IP, L2
from .filters import STRATEGIES, FilteredSearcher, selectivity_of
from .hnsw import HNSWIndex
from .ivf import IVFIndex
from .kmeans import KMeansResult, kmeans
from .metrics import exact_neighbors, mean_recall, recall_at_k

__version__ = "0.1.0"

__all__ = [
    "BruteForceIndex",
    "BuildStats",
    "COSINE",
    "Dataset",
    "FASHION_MNIST_CLASSES",
    "FilteredSearcher",
    "HNSWIndex",
    "IP",
    "IVFIndex",
    "Index",
    "KMeansResult",
    "L2",
    "STRATEGIES",
    "SearchResult",
    "attribute_mask",
    "exact_neighbors",
    "kmeans",
    "label_mask",
    "load_fashion_mnist",
    "load_sift",
    "make_clusters",
    "make_uniform",
    "mean_recall",
    "read_fvecs",
    "read_idx",
    "read_ivecs",
    "recall_at_k",
    "selectivity_of",
]
