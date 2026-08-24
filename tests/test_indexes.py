import numpy as np
import pytest

from vecsearch import (BruteForceIndex, HNSWIndex, IVFIndex, exact_neighbors,
                       make_clusters, mean_recall, recall_at_k)


@pytest.fixture(scope="module")
def data():
    return make_clusters(n=2000, dim=24, n_clusters=8, n_queries=30, seed=0)


@pytest.fixture(scope="module")
def truth(data):
    return exact_neighbors(data.vectors, data.queries, k=10)


@pytest.fixture(scope="module")
def graph(data):
    """One HNSW build shared across the module -- construction is the slow part."""
    return HNSWIndex(m=16, ef_construction=100, seed=0).add(data.vectors)


@pytest.fixture(scope="module")
def coarse(data):
    return IVFIndex(n_list=32, seed=0).add(data.vectors)


def test_brute_force_is_exact(data, truth):
    index = BruteForceIndex().add(data.vectors)
    results = index.search_batch(data.queries, k=10)
    assert mean_recall(results, truth, 10) == 1.0


def test_brute_force_distances_are_sorted_and_correct(data):
    index = BruteForceIndex().add(data.vectors)
    result = index.search(data.queries[0], k=10)
    assert np.all(np.diff(result.distances) >= -1e-5)
    expected = np.linalg.norm(data.vectors[result.labels[0]] - data.queries[0])
    assert result.distances[0] == pytest.approx(expected, rel=1e-3)


def test_hnsw_reaches_high_recall(data, truth, graph):
    results = [graph.search(q, k=10, ef=128) for q in data.queries]
    assert mean_recall(results, truth, 10) >= 0.95


def test_hnsw_recall_increases_with_beam_width(data, truth, graph):
    narrow = mean_recall([graph.search(q, k=10, ef=10) for q in data.queries], truth, 10)
    wide = mean_recall([graph.search(q, k=10, ef=200) for q in data.queries], truth, 10)
    assert wide >= narrow


def test_hnsw_beats_brute_force_on_distance_count(data, graph):
    result = graph.search(data.queries[0], k=10, ef=64)
    assert result.n_distances < data.n / 3


def test_hnsw_graph_is_connected_enough(data, graph):
    """Every node should have neighbours on layer 0, or searches can dead-end."""
    layer0 = graph._graph[0]
    assert len(layer0) == data.n
    assert all(len(links) > 0 for links in layer0.values())


def test_hnsw_respects_degree_cap(graph):
    """Layer 0 allows 2*m links; the layers above allow m."""
    assert all(len(links) <= graph.m0 for links in graph._graph[0].values())
    for layer in graph._graph[1:]:
        assert all(len(links) <= graph.m for links in layer.values())


def test_hnsw_levels_follow_expected_decay(data, graph):
    sizes = graph.build_stats.extra["layer_sizes"]
    assert sizes[0] == data.n
    for lower, upper in zip(sizes, sizes[1:]):
        assert upper < lower, "each layer should be sparser than the one below"


def test_ivf_recall_increases_with_probes(data, truth, coarse):
    few = mean_recall([coarse.search(q, k=10, n_probe=1) for q in data.queries], truth, 10)
    many = mean_recall([coarse.search(q, k=10, n_probe=32) for q in data.queries], truth, 10)
    assert many >= few
    assert many == pytest.approx(1.0, abs=1e-6)


def test_ivf_lists_partition_the_dataset(data, coarse):
    combined = np.sort(np.concatenate(coarse.lists))
    assert np.array_equal(combined, np.arange(data.n))


def test_indexes_agree_on_the_nearest_neighbour(data, graph):
    brute = BruteForceIndex().add(data.vectors)
    agree = sum(
        brute.search(q, k=1).labels[0] == graph.search(q, k=1, ef=200).labels[0]
        for q in data.queries
    )
    assert agree / len(data.queries) >= 0.9


def test_cosine_metric_ignores_magnitude():
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(200, 16)).astype(np.float32)
    index = BruteForceIndex(metric="cosine").add(vectors)
    query = vectors[7]
    assert index.search(query, k=1).labels[0] == 7
    assert index.search(query * 100.0, k=1).labels[0] == 7


def test_search_on_empty_index_raises():
    with pytest.raises(RuntimeError):
        HNSWIndex().search(np.zeros(4, dtype=np.float32))


def test_dimension_mismatch_raises(data):
    index = HNSWIndex(seed=0).add(data.vectors)
    with pytest.raises(ValueError):
        index.search(np.zeros(data.dim + 1, dtype=np.float32), k=1)


def test_incremental_add_keeps_index_searchable(data):
    index = HNSWIndex(m=8, ef_construction=64, seed=0)
    index.add(data.vectors[:1000])
    index.add(data.vectors[1000:2000])
    assert index.size == 2000
    result = index.search(data.queries[0], k=10, ef=64)
    assert len(result) == 10
    assert result.labels.max() < 2000


def test_recall_at_k_handles_padding():
    assert recall_at_k(np.array([1, 2, 3]), np.array([1, 2, -1, -1])) == 1.0
    assert recall_at_k(np.array([9]), np.array([1, 2])) == 0.0
