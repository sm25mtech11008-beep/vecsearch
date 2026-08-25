#!/usr/bin/env python
"""Run the benchmarks and write results to JSON.

    python scripts/run_bench.py recall                # recall vs cost curve
    python scripts/run_bench.py selectivity           # filter strategy crossover
    python scripts/run_bench.py all --n 50000

Add ``--sift path/to/sift`` to run against real SIFT vectors instead of
synthetic clusters.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vecsearch import bench, datasets  # noqa: E402


def build_dataset(args) -> "datasets.Dataset":
    if args.fashion_mnist:
        print(f"Loading Fashion-MNIST from {args.fashion_mnist} (limit={args.n}) ...")
        return datasets.load_fashion_mnist(
            args.fashion_mnist, limit=args.n, n_queries=args.queries, seed=args.seed,
        )
    if args.sift:
        print(f"Loading SIFT from {args.sift} (limit={args.n}) ...")
        return datasets.load_sift(args.sift, limit=args.n, n_queries=args.queries)
    print(f"Generating {args.n} {args.data} vectors in {args.dim}d ...")
    if args.data == "uniform":
        return datasets.make_uniform(
            n=args.n, dim=args.dim, n_queries=args.queries, seed=args.seed,
        )
    return datasets.make_clusters(
        n=args.n, dim=args.dim, n_clusters=args.clusters,
        n_queries=args.queries, seed=args.seed,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", choices=["recall", "selectivity", "labels", "all"],
                        help="which benchmark to run")
    parser.add_argument("--n", type=int, default=10_000, help="dataset size")
    parser.add_argument("--dim", type=int, default=128, help="vector dimension")
    parser.add_argument("--data", choices=["uniform", "clusters"], default="uniform",
                        help="uniform is the harder case and shows a real tradeoff curve")
    parser.add_argument("--clusters", type=int, default=16, help="synthetic cluster count")
    parser.add_argument("--queries", type=int, default=100, help="number of queries")
    parser.add_argument("--k", type=int, default=10, help="neighbours to retrieve")
    parser.add_argument("--m", type=int, default=16, help="HNSW links per node")
    parser.add_argument("--ef-construction", type=int, default=100)
    parser.add_argument("--ef", type=int, default=64,
                        help="beam width for the selectivity experiment")
    parser.add_argument("--n-list", type=int, default=64, help="IVF cell count")
    parser.add_argument("--metric", default="l2", choices=["l2", "ip", "cosine"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sift", default=None, help="directory holding sift_base.fvecs")
    parser.add_argument("--fashion-mnist", nargs="?", const="data/fashion-mnist",
                        default=None, metavar="DIR",
                        help="use real Fashion-MNIST vectors and their real class "
                             "labels (default dir: data/fashion-mnist)")
    parser.add_argument("--out", default="results", help="output directory")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    data = build_dataset(args)
    print(f"  {data}\n")

    started = time.perf_counter()

    if args.experiment in ("recall", "all"):
        print("Recall vs cost")
        print("-" * 68)
        rows = bench.sweep_recall_cost(
            data.vectors, data.queries, k=args.k, m=args.m,
            ef_construction=args.ef_construction, n_list=args.n_list,
            metric=args.metric, seed=args.seed,
        )
        path = os.path.join(args.out, "recall_cost.json")
        bench.save(rows, path)
        print(f"\n  -> {path}\n")

    if args.experiment in ("selectivity", "all"):
        print("Filter strategy vs selectivity")
        print("-" * 68)
        rows = bench.sweep_selectivity(
            data, k=args.k, ef=args.ef, m=args.m,
            ef_construction=args.ef_construction, metric=args.metric, seed=args.seed,
        )
        path = os.path.join(args.out, "selectivity.json")
        bench.save(rows, path)
        print(f"\n  -> {path}\n")

    if args.experiment in ("labels", "all") and not args.fashion_mnist:
        # Synthetic cluster_ids are k-means artefacts, not real metadata; the
        # true-vs-shuffled comparison is only meaningful on genuine labels.
        if args.experiment == "labels":
            print("The 'labels' experiment needs real class labels; "
                  "pass --fashion-mnist.")
            return 2
        print("Skipping the labels experiment (needs --fashion-mnist).\n")

    if args.experiment in ("labels", "all") and args.fashion_mnist:
        print("Real labels: true vs shuffled")
        print("-" * 68)
        rows = bench.sweep_real_labels(
            data, k=args.k, ef=args.ef, m=args.m,
            ef_construction=args.ef_construction, metric=args.metric, seed=args.seed,
        )
        path = os.path.join(args.out, "labels.json")
        bench.save(rows, path)
        print(f"\n  -> {path}\n")

    print(f"Done in {time.perf_counter() - started:.1f}s. "
          f"Plot with: python scripts/plot_results.py --results {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
