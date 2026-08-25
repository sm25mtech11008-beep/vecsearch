"""Benchmark harness.

Every measurement pairs a quality number with a cost number, because either one
alone is meaningless -- any index can hit perfect recall by scanning everything,
and any index can hit enormous throughput by returning garbage.

Cost is reported two ways. Wall-clock QPS is what a user feels but depends on
the machine. Distance computations are hardware-independent and are what
actually isolate the algorithmic win, so ``speedup`` is measured against an
exhaustive scan of the same data in the same language.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field

import numpy as np

from .brute import BruteForceIndex
from .filters import FilteredSearcher, selectivity_of
from .hnsw import HNSWIndex
from .ivf import IVFIndex
from .metrics import exact_neighbors, mask_locality, mean_recall


@dataclass
class BenchRow:
    index: str
    k: int
    recall: float
    qps: float
    mean_distances: float
    speedup: float
    n_vectors: int
    build_seconds: float = 0.0
    strategy: str | None = None
    selectivity: float | None = None
    correlation: float | None = None
    locality: float | None = None
    params: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return asdict(self)


def _time_queries(search_fn, queries: np.ndarray, repeats: int = 1):
    """Run every query ``repeats`` times, returning results and best-run QPS."""
    best = float("inf")
    results = []
    for _ in range(max(1, repeats)):
        started = time.perf_counter()
        results = [search_fn(q) for q in queries]
        best = min(best, time.perf_counter() - started)
    qps = len(queries) / best if best > 0 else float("inf")
    return results, qps


def evaluate(index, queries: np.ndarray, truth: np.ndarray, k: int = 10,
             label: str | None = None, baseline_distances: float | None = None,
             repeats: int = 1, params: dict | None = None,
             **search_kwargs) -> BenchRow:
    """Measure one index at one parameter setting."""
    results, qps = _time_queries(
        lambda q: index.search(q, k=k, **search_kwargs), queries, repeats
    )

    recall = mean_recall(results, truth, k)
    mean_dist = float(np.mean([r.n_distances for r in results])) if results else 0.0
    baseline = baseline_distances if baseline_distances is not None else float(index.size)
    speedup = baseline / mean_dist if mean_dist > 0 else float("inf")

    return BenchRow(
        index=label or type(index).__name__,
        k=k,
        recall=recall,
        qps=qps,
        mean_distances=mean_dist,
        speedup=speedup,
        n_vectors=int(getattr(index, "size", 0)),
        build_seconds=float(getattr(index, "build_stats").seconds)
            if hasattr(index, "build_stats") else 0.0,
        strategy=search_kwargs.get("strategy"),
        params=params or {},
    )


def sweep_recall_cost(vectors: np.ndarray, queries: np.ndarray, k: int = 10,
                      ef_values=(8, 16, 32, 64, 128, 256),
                      n_probe_values=(1, 2, 4, 8, 16, 32),
                      m: int = 16, ef_construction: int = 200,
                      n_list: int = 64, metric: str = "l2",
                      seed: int = 0, repeats: int = 1,
                      verbose: bool = True) -> list[BenchRow]:
    """The core recall-versus-cost curve for HNSW and IVF.

    Sweeping the beam width (HNSW) and probe count (IVF) traces out each
    index's accuracy/work tradeoff, which is the plot that tells you whether an
    implementation is any good.
    """
    truth = exact_neighbors(vectors, queries, k=k, metric=metric)
    rows: list[BenchRow] = []

    brute = BruteForceIndex(metric=metric).add(vectors)
    baseline = float(brute.size)
    rows.append(evaluate(brute, queries, truth, k=k, label="brute",
                         baseline_distances=baseline, repeats=repeats))
    if verbose:
        print(f"  brute      recall={rows[-1].recall:.3f}  qps={rows[-1].qps:8.1f}")

    graph = HNSWIndex(m=m, ef_construction=ef_construction, metric=metric, seed=seed)
    graph.add(vectors)
    if verbose:
        print(f"  built HNSW in {graph.build_stats.seconds:.1f}s "
              f"(max level {graph.build_stats.extra.get('max_level')}, "
              f"mean degree {graph.build_stats.extra.get('mean_degree', 0):.1f})")
    for ef in ef_values:
        row = evaluate(graph, queries, truth, k=k, label="hnsw",
                       baseline_distances=baseline, repeats=repeats,
                       params={"ef": ef, "m": m}, ef=ef)
        rows.append(row)
        if verbose:
            print(f"  hnsw  ef={ef:<4} recall={row.recall:.3f}  qps={row.qps:8.1f}  "
                  f"dists={row.mean_distances:8.0f}  speedup={row.speedup:6.1f}x")

    coarse = IVFIndex(n_list=n_list, metric=metric, seed=seed).add(vectors)
    if verbose:
        print(f"  built IVF in {coarse.build_stats.seconds:.1f}s "
              f"({n_list} lists, mean length "
              f"{coarse.build_stats.extra.get('mean_list_len', 0):.0f})")
    for n_probe in n_probe_values:
        if n_probe > n_list:
            continue
        row = evaluate(coarse, queries, truth, k=k, label="ivf",
                       baseline_distances=baseline, repeats=repeats,
                       params={"n_probe": n_probe, "n_list": n_list}, n_probe=n_probe)
        rows.append(row)
        if verbose:
            print(f"  ivf   np={n_probe:<4} recall={row.recall:.3f}  qps={row.qps:8.1f}  "
                  f"dists={row.mean_distances:8.0f}  speedup={row.speedup:6.1f}x")

    return rows


def sweep_selectivity(dataset, k: int = 10,
                      selectivities=(0.001, 0.005, 0.01, 0.05, 0.1, 0.25, 0.5),
                      correlations=(0.0, 0.9), ef: int = 64, m: int = 16,
                      ef_construction: int = 200, metric: str = "l2",
                      seed: int = 0, verbose: bool = True) -> list[BenchRow]:
    """The headline experiment: filter strategy versus selectivity.

    For each selectivity level, all three strategies answer the same queries
    under the same filter and are graded against ground truth computed under
    that same filter. Post-filtering's recall should fall off sharply as
    selectivity drops, while predicate-aware traversal holds.
    """
    from .datasets import attribute_mask

    searcher = FilteredSearcher.build(
        dataset.vectors, m=m, ef_construction=ef_construction,
        metric=metric, seed=seed, with_ivf=False,
    )
    if verbose:
        print(f"  built HNSW over {dataset.n} vectors in "
              f"{searcher.graph.build_stats.seconds:.1f}s")

    rows: list[BenchRow] = []
    for correlation in correlations:
        for selectivity in selectivities:
            mask = attribute_mask(dataset.cluster_ids, selectivity,
                                  correlation=correlation, seed=seed)
            actual = selectivity_of(mask)
            truth = exact_neighbors(dataset.vectors, dataset.queries, k=k,
                                    mask=mask, metric=metric)

            for strategy in ("pre", "post", "aware"):
                results, qps = _time_queries(
                    lambda q, s=strategy: searcher.search(
                        q, k=k, mask=mask, strategy=s, ef=ef
                    ),
                    dataset.queries,
                )
                recall = mean_recall(results, truth, k)
                mean_dist = float(np.mean([r.n_distances for r in results]))
                rows.append(BenchRow(
                    index=f"hnsw-{strategy}", k=k, recall=recall, qps=qps,
                    mean_distances=mean_dist,
                    speedup=dataset.n / mean_dist if mean_dist > 0 else float("inf"),
                    n_vectors=dataset.n, strategy=strategy,
                    selectivity=actual, correlation=correlation,
                    params={"ef": ef, "m": m},
                ))
                if verbose:
                    print(f"  corr={correlation:.1f}  sel={actual:6.3f}  "
                          f"{strategy:<6} recall={recall:.3f}  "
                          f"dists={mean_dist:8.0f}  qps={qps:7.1f}")
    return rows


def sweep_real_labels(dataset, k: int = 10,
                      selectivities=(0.01, 0.05, 0.1, 0.25, 0.5),
                      ef: int = 64, m: int = 16, ef_construction: int = 200,
                      metric: str = "l2", seed: int = 0,
                      locality_sample: int = 1500,
                      verbose: bool = True) -> list[BenchRow]:
    """The correlation experiment, run on real metadata instead of a knob.

    ``dataset.cluster_ids`` must be genuine class labels. Two conditions are
    compared at every selectivity:

    ``true``
        The filter is a union of real semantic categories, so its correlation
        with vector geometry is whatever the dataset actually has.

    ``shuffled``
        The same labels randomly permuted across points, then filtered by the
        same rule. Selectivity and class sizes are identical; only the link to
        geometry is destroyed.

    Holding the mechanism fixed and varying only the geometry link is what the
    synthetic ``correlation`` knob cannot do -- it changes how the mask is
    *sampled*, so its two ends differ in more than one respect. Here the
    conditions differ in exactly one, and :func:`mask_locality` reports how
    large that difference actually is.
    """
    from .datasets import label_mask

    labels = np.asarray(dataset.cluster_ids)
    conditions = {
        "true": labels,
        "shuffled": np.random.default_rng(seed).permutation(labels),
    }

    searcher = FilteredSearcher.build(
        dataset.vectors, m=m, ef_construction=ef_construction,
        metric=metric, seed=seed, with_ivf=False,
    )
    if verbose:
        print(f"  built HNSW over {dataset.n} x {dataset.dim} vectors in "
              f"{searcher.graph.build_stats.seconds:.1f}s")

    rows: list[BenchRow] = []
    for condition, condition_labels in conditions.items():
        for selectivity in selectivities:
            mask = label_mask(condition_labels, selectivity, seed=seed)
            actual = selectivity_of(mask)
            locality = mask_locality(dataset.vectors, mask, k=k,
                                     sample=locality_sample, metric=metric, seed=seed)
            truth = exact_neighbors(dataset.vectors, dataset.queries, k=k,
                                    mask=mask, metric=metric)

            for strategy in ("pre", "post", "aware"):
                results, qps = _time_queries(
                    lambda q, s=strategy: searcher.search(
                        q, k=k, mask=mask, strategy=s, ef=ef
                    ),
                    dataset.queries,
                )
                recall = mean_recall(results, truth, k)
                mean_dist = float(np.mean([r.n_distances for r in results]))
                rows.append(BenchRow(
                    index=f"hnsw-{strategy}", k=k, recall=recall, qps=qps,
                    mean_distances=mean_dist,
                    speedup=dataset.n / mean_dist if mean_dist > 0 else float("inf"),
                    n_vectors=dataset.n, strategy=strategy,
                    selectivity=actual, correlation=None, locality=locality,
                    params={"ef": ef, "m": m, "condition": condition,
                            "dataset": dataset.name},
                ))
                if verbose:
                    print(f"  {condition:<9} sel={actual:6.3f}  loc={locality:5.2f}  "
                          f"{strategy:<6} recall={recall:.3f}  "
                          f"dists={mean_dist:8.0f}  qps={qps:7.1f}")
    return rows


def save(rows: list[BenchRow], path: str) -> None:
    """Write results as JSON for the plotting script to pick up."""
    with open(path, "w", encoding="utf-8") as handle:
        json.dump([r.as_dict() for r in rows], handle, indent=2)


def load(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)
