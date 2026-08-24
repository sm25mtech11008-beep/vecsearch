"""Tests for filtered search.

The interesting ones encode the finding the project exists to demonstrate:
post-filtering's recall collapses as the filter narrows, and predicate-aware
traversal does not.
"""

import numpy as np
import pytest

from vecsearch import (FilteredSearcher, attribute_mask, exact_neighbors,
                       make_clusters, mean_recall, selectivity_of)


@pytest.fixture(scope="module")
def data():
    return make_clusters(n=2500, dim=24, n_clusters=10, n_queries=30, seed=0)


@pytest.fixture(scope="module")
def searcher(data):
    return FilteredSearcher.build(data.vectors, m=16, ef_construction=100,
                                  seed=0, with_ivf=False)


def _recall(searcher, data, mask, strategy, k=10, ef=64):
    truth = exact_neighbors(data.vectors, data.queries, k=k, mask=mask)
    results = [searcher.search(q, k=k, mask=mask, strategy=strategy, ef=ef)
               for q in data.queries]
    return mean_recall(results, truth, k)


def test_attribute_mask_hits_requested_selectivity(data):
    for target in (0.01, 0.1, 0.5):
        for correlation in (0.0, 0.5, 1.0):
            mask = attribute_mask(data.cluster_ids, target,
                                  correlation=correlation, seed=0)
            assert selectivity_of(mask) == pytest.approx(target, abs=0.002)


def test_correlation_changes_how_matches_are_distributed(data):
    """At high correlation the filter should concentrate inside few clusters."""
    scattered = attribute_mask(data.cluster_ids, 0.2, correlation=0.0, seed=0)
    clustered = attribute_mask(data.cluster_ids, 0.2, correlation=1.0, seed=0)

    def spread(mask):
        counts = np.bincount(data.cluster_ids[mask],
                             minlength=int(data.cluster_ids.max()) + 1)
        return float((counts > 0).sum())

    assert spread(clustered) < spread(scattered)


def test_pre_filter_is_exact_at_every_selectivity(searcher, data):
    for selectivity in (0.01, 0.1, 0.5):
        mask = attribute_mask(data.cluster_ids, selectivity, correlation=0.0, seed=0)
        assert _recall(searcher, data, mask, "pre") == pytest.approx(1.0)


def test_post_filter_collapses_at_low_selectivity(searcher, data):
    """The headline failure mode: the graph walk never reaches the matches."""
    mask = attribute_mask(data.cluster_ids, 0.01, correlation=0.0, seed=0)
    assert _recall(searcher, data, mask, "post") < 0.5


def test_predicate_aware_holds_recall_where_post_filter_fails(searcher, data):
    mask = attribute_mask(data.cluster_ids, 0.01, correlation=0.0, seed=0)
    post = _recall(searcher, data, mask, "post")
    aware = _recall(searcher, data, mask, "aware")
    assert aware > post + 0.3, f"aware={aware:.3f} should clearly beat post={post:.3f}"
    assert aware >= 0.8


def test_strategies_converge_when_the_filter_is_wide(searcher, data):
    """With most of the dataset kept, post-filtering has nothing to lose."""
    mask = attribute_mask(data.cluster_ids, 0.9, correlation=0.0, seed=0)
    post = _recall(searcher, data, mask, "post")
    aware = _recall(searcher, data, mask, "aware")
    assert abs(post - aware) < 0.15
    assert post > 0.8


def test_aware_costs_more_than_post(searcher, data):
    """Predicate-aware traversal buys its recall with extra distance work."""
    mask = attribute_mask(data.cluster_ids, 0.01, correlation=0.0, seed=0)
    post = searcher.search(data.queries[0], k=10, mask=mask, strategy="post", ef=64)
    aware = searcher.search(data.queries[0], k=10, mask=mask, strategy="aware", ef=64)
    assert aware.n_distances > post.n_distances


def test_pre_filter_cost_tracks_selectivity(searcher, data):
    narrow = attribute_mask(data.cluster_ids, 0.01, seed=0)
    wide = attribute_mask(data.cluster_ids, 0.5, seed=0)
    cheap = searcher.search(data.queries[0], k=10, mask=narrow, strategy="pre")
    dear = searcher.search(data.queries[0], k=10, mask=wide, strategy="pre")
    assert cheap.n_distances < dear.n_distances


def test_results_always_satisfy_the_filter(searcher, data):
    mask = attribute_mask(data.cluster_ids, 0.05, correlation=0.5, seed=0)
    for strategy in ("pre", "post", "aware"):
        result = searcher.search(data.queries[0], k=10, mask=mask, strategy=strategy)
        assert mask[result.labels].all(), f"{strategy} returned a non-matching vector"


def test_unknown_strategy_raises(searcher, data):
    mask = attribute_mask(data.cluster_ids, 0.1, seed=0)
    with pytest.raises(ValueError):
        searcher.search(data.queries[0], k=10, mask=mask, strategy="magic")


def test_wrong_size_mask_raises(searcher, data):
    with pytest.raises(ValueError):
        searcher.search(data.queries[0], k=10,
                        mask=np.ones(data.n + 5, dtype=bool), strategy="aware")
