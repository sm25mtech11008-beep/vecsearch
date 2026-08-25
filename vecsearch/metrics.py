"""Ground truth and recall.

Recall is measured against exact neighbours computed by exhaustive scan, under
exactly the same filter the approximate search was given -- otherwise a
filtered search is being graded against an unfiltered answer key and every
number is meaningless.
"""

from __future__ import annotations

import numpy as np

from . import distance
from .base import SearchResult


def exact_neighbors(vectors: np.ndarray, queries: np.ndarray, k: int = 10,
                    mask: np.ndarray | None = None,
                    metric: str = distance.L2) -> np.ndarray:
    """Exact k nearest neighbours for each query. Returns (n_queries, k) int32.

    Rows are padded with ``-1`` when fewer than k vectors satisfy the mask.
    """
    vectors = distance.prepare(vectors, metric)
    queries = distance.prepare(np.atleast_2d(queries), metric)

    ids = (np.arange(vectors.shape[0], dtype=np.int64) if mask is None
           else np.flatnonzero(np.asarray(mask, dtype=bool)))
    if ids.size == 0:
        return np.full((queries.shape[0], k), -1, dtype=np.int32)

    block = distance.matrix(queries, vectors[ids], metric)
    take = min(k, ids.size)
    part = np.argpartition(block, take - 1, axis=1)[:, :take]
    rows = np.arange(block.shape[0])[:, None]
    order = np.take_along_axis(part, np.argsort(block[rows, part], axis=1), axis=1)

    out = np.full((queries.shape[0], k), -1, dtype=np.int32)
    out[:, :take] = ids[order].astype(np.int32)
    return out


def mask_locality(vectors: np.ndarray, mask: np.ndarray, k: int = 10,
                  sample: int = 2000, metric: str = distance.L2,
                  seed: int = 0) -> float:
    """How spatially clumped a filter's matches are. 1.0 means "not at all".

    For a random sample of matching points, this measures the fraction of each
    one's ``k`` nearest neighbours (over the *whole* dataset) that also match,
    then divides by the filter's selectivity.

    A filter scattered uniformly at random scores 1.0: a match's neighbourhood
    looks like the dataset average. A filter that follows real semantic
    categories scores well above 1.0, because matches sit next to matches. That
    ratio is the thing the ``correlation`` knob in :func:`attribute_mask`
    synthesises, measured directly instead -- which is what makes it usable on
    real metadata, where there is no knob to read off.
    """
    mask = np.asarray(mask, dtype=bool)
    ids = np.flatnonzero(mask)
    selectivity = ids.size / mask.size if mask.size else 0.0
    if ids.size == 0 or selectivity == 0.0:
        return float("nan")

    prepared = distance.prepare(vectors, metric)
    rng = np.random.default_rng(seed)
    probe = ids if ids.size <= sample else rng.choice(ids, size=sample, replace=False)

    take = min(k + 1, prepared.shape[0])
    hits = []
    for start in range(0, probe.size, 512):
        chunk = probe[start:start + 512]
        block = distance.matrix(prepared[chunk], prepared, metric)
        block[np.arange(chunk.size), chunk] = np.inf   # never count self
        nearest = np.argpartition(block, take - 1, axis=1)[:, :take]
        # argpartition may still surface self if distances tie; drop it by rank
        keep = np.take_along_axis(block, nearest, axis=1)
        order = np.argsort(keep, axis=1)[:, :k]
        hits.append(mask[np.take_along_axis(nearest, order, axis=1)].mean(axis=1))

    return float(np.concatenate(hits).mean() / selectivity)


def recall_at_k(predicted, truth, k: int | None = None) -> float:
    """Fraction of the true neighbours that appear in the prediction.

    Padding entries (``-1``) are excluded from the denominator, so a query with
    only three matching vectors is scored out of three rather than out of k.
    """
    if isinstance(predicted, SearchResult):
        predicted = predicted.labels
    predicted = np.asarray(predicted).ravel()
    truth = np.asarray(truth).ravel()
    truth = truth[truth >= 0]

    if k is not None:
        predicted = predicted[:k]
        truth = truth[:k]
    if truth.size == 0:
        return 1.0
    return float(np.isin(truth, predicted).sum()) / float(truth.size)


def mean_recall(results, truth: np.ndarray, k: int | None = None) -> float:
    truth = np.atleast_2d(truth)
    if len(results) == 0:
        return 0.0
    return float(np.mean([recall_at_k(r, truth[i], k) for i, r in enumerate(results)]))
