#!/usr/bin/env python
"""A guided tour of the library in about a minute.

    python examples/quickstart.py

Walks through the three things this package exists to show: that HNSW finds
the right neighbours while touching a fraction of the data, that the beam
width is a dial between accuracy and work, and that a metadata filter breaks
the graph unless you search it differently.
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vecsearch import (BruteForceIndex, FilteredSearcher, HNSWIndex, IVFIndex,  # noqa: E402
                       attribute_mask, exact_neighbors, make_clusters,
                       mean_recall, selectivity_of)

K = 10
RULE = "-" * 62


def banner(title: str) -> None:
    print(f"\n{title}\n{RULE}")


def main() -> int:
    print("Building a 6,000-vector dataset in 64 dimensions ...")
    data = make_clusters(n=6000, dim=64, n_clusters=12, n_queries=30, seed=0)
    truth = exact_neighbors(data.vectors, data.queries, k=K)
    print(f"  {data}")

    # ------------------------------------------------------------------
    banner("1. Exhaustive search is exact, and that is all it has going for it")
    brute = BruteForceIndex().add(data.vectors)
    started = time.perf_counter()
    brute_results = brute.search_batch(data.queries, k=K)
    elapsed = time.perf_counter() - started
    print(f"  recall@{K} = {mean_recall(brute_results, truth, K):.3f} "
          f"(by definition)  |  {data.n} distances per query  "
          f"|  {len(data.queries) / elapsed:.0f} queries/sec")

    # ------------------------------------------------------------------
    banner("2. HNSW: same answers, a fraction of the work")
    started = time.perf_counter()
    graph = HNSWIndex(m=8, ef_construction=100, seed=0).add(data.vectors)
    print(f"  built in {time.perf_counter() - started:.1f}s  |  "
          f"layer sizes {graph.build_stats.extra['layer_sizes']}  |  "
          f"mean degree {graph.build_stats.extra['mean_degree']:.1f}")
    print(f"\n  {'beam (ef)':>10}  {'recall':>7}  {'distances':>10}  {'speedup':>8}")
    for ef in (8, 16, 32, 64, 128):
        results = [graph.search(q, k=K, ef=ef) for q in data.queries]
        mean_dist = np.mean([r.n_distances for r in results])
        print(f"  {ef:>10}  {mean_recall(results, truth, K):>7.3f}  "
              f"{mean_dist:>10.0f}  {data.n / mean_dist:>7.1f}x")
    print("\n  Recall is bought with distance computations. There is no free setting.")

    # ------------------------------------------------------------------
    banner("3. IVF: the same tradeoff, made differently")
    coarse = IVFIndex(n_list=64, seed=0).add(data.vectors)
    print(f"  {'probes':>10}  {'recall':>7}  {'distances':>10}  {'speedup':>8}")
    for n_probe in (1, 2, 4, 8, 16):
        results = [coarse.search(q, k=K, n_probe=n_probe) for q in data.queries]
        mean_dist = np.mean([r.n_distances for r in results])
        print(f"  {n_probe:>10}  {mean_recall(results, truth, K):>7.3f}  "
              f"{mean_dist:>10.0f}  {data.n / mean_dist:>7.1f}x")

    # ------------------------------------------------------------------
    banner("4. Add a filter, and the graph search quietly breaks")
    searcher = FilteredSearcher(data.vectors, graph=graph)
    print(f"  {'selectivity':>12}  {'strategy':>10}  {'recall':>7}  {'distances':>10}")
    for target in (0.005, 0.02, 0.10, 0.50):
        mask = attribute_mask(data.cluster_ids, target, correlation=0.0, seed=0)
        filtered_truth = exact_neighbors(data.vectors, data.queries, k=K, mask=mask)
        for strategy in ("pre", "post", "aware"):
            results = [searcher.search(q, k=K, mask=mask, strategy=strategy, ef=64)
                       for q in data.queries]
            mean_dist = np.mean([r.n_distances for r in results])
            print(f"  {selectivity_of(mask):>12.3f}  {strategy:>10}  "
                  f"{mean_recall(results, filtered_truth, K):>7.3f}  {mean_dist:>10.0f}")
        print()

    print("  Post-filtering searches as though the filter did not exist, then throws")
    print("  the results away. The narrower the filter, the less survives.")
    print("  Predicate-aware traversal walks through non-matching nodes to stay")
    print("  connected, and pays for its recall in extra distance computations.")
    print("\n  Which one wins depends on selectivity -- and choosing correctly per")
    print("  query, without knowing the selectivity up front, is an open problem.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
