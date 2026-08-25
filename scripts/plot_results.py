#!/usr/bin/env python
"""Turn benchmark JSON into the two plots that carry the README.

    python scripts/plot_results.py --results results

Produces:
    recall_vs_cost.png    accuracy bought per distance computation
    selectivity.png       where each filter strategy wins, and where it breaks
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover
    raise SystemExit("matplotlib is required for plotting: pip install matplotlib")

COLORS = {
    "hnsw": "#4F46E5", "ivf": "#C2600C", "brute": "#79839A",
    "pre": "#0E7C6B", "post": "#C81E4E", "aware": "#4F46E5",
    "true": "#C81E4E", "shuffled": "#79839A",
}


def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=12, weight="600", pad=12)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.grid(True, alpha=0.25, linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=9)


def plot_recall_cost(rows, out_path):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    for name in ("hnsw", "ivf"):
        pts = sorted((r for r in rows if r["index"] == name),
                     key=lambda r: r["mean_distances"])
        if not pts:
            continue
        left.plot([r["mean_distances"] for r in pts], [r["recall"] for r in pts],
                  "o-", color=COLORS[name], label=name.upper(), linewidth=1.8,
                  markersize=5)
        right.plot([r["recall"] for r in pts], [r["qps"] for r in pts],
                   "o-", color=COLORS[name], label=name.upper(), linewidth=1.8,
                   markersize=5)

    brute = next((r for r in rows if r["index"] == "brute"), None)
    if brute:
        left.axvline(brute["mean_distances"], color=COLORS["brute"], linestyle="--",
                     linewidth=1.2, label="exhaustive scan")

    left.set_xscale("log")
    _style(left, "Recall is bought with distance computations",
           "mean distance computations per query (log)", f"recall@{rows[0]['k']}")
    left.set_ylim(0, 1.02)
    left.legend(fontsize=9, frameon=False)

    right.set_yscale("log")
    _style(right, "Throughput falls as recall rises",
           f"recall@{rows[0]['k']}", "queries per second (log)")
    right.legend(fontsize=9, frameon=False)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"  -> {out_path}")


def plot_selectivity(rows, out_path):
    correlations = sorted({r["correlation"] for r in rows})
    fig, axes = plt.subplots(1, len(correlations), figsize=(5.6 * len(correlations), 4.4),
                             squeeze=False)

    for col, correlation in enumerate(correlations):
        ax = axes[0][col]
        for strategy in ("pre", "post", "aware"):
            pts = sorted((r for r in rows
                          if r["strategy"] == strategy and r["correlation"] == correlation),
                         key=lambda r: r["selectivity"])
            if not pts:
                continue
            ax.plot([r["selectivity"] for r in pts], [r["recall"] for r in pts],
                    "o-", color=COLORS[strategy], label=f"{strategy}-filter",
                    linewidth=1.8, markersize=5)
        ax.set_xscale("log")
        ax.set_ylim(0, 1.02)
        _style(ax, f"Filter–geometry correlation = {correlation:.1f}",
               "selectivity (fraction of dataset kept, log)", f"recall@{rows[0]['k']}")
        ax.legend(fontsize=9, frameon=False, loc="lower right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"  -> {out_path}")


def plot_labels(rows, out_path):
    """The real-metadata experiment: true class labels versus shuffled ones.

    Both conditions hold selectivity and class sizes fixed; only the filter's
    correlation with vector geometry differs. Any gap between the panels is
    caused by that alone.
    """
    conditions = ("true", "shuffled")
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.4))

    for col, condition in enumerate(conditions):
        ax = axes[col]
        subset = [r for r in rows if r["params"].get("condition") == condition]
        localities = [r["locality"] for r in subset if r.get("locality")]
        mean_locality = sum(localities) / len(localities) if localities else float("nan")

        for strategy in ("pre", "post", "aware"):
            pts = sorted((r for r in subset if r["strategy"] == strategy),
                         key=lambda r: r["selectivity"])
            if not pts:
                continue
            ax.plot([r["selectivity"] for r in pts], [r["recall"] for r in pts],
                    "o-", color=COLORS[strategy], label=f"{strategy}-filter",
                    linewidth=1.8, markersize=5)
        ax.set_xscale("log")
        ax.set_ylim(0, 1.02)
        label = ("real class labels" if condition == "true"
                 else "same labels, shuffled")
        _style(ax, f"{label}  (locality {mean_locality:.1f}x)",
               "selectivity (log)", f"recall@{rows[0]['k']}")
        ax.legend(fontsize=9, frameon=False, loc="lower right")

    ax = axes[2]
    for condition in conditions:
        pts = sorted((r for r in rows
                      if r["strategy"] == "post"
                      and r["params"].get("condition") == condition),
                     key=lambda r: r["selectivity"])
        if not pts:
            continue
        name = "real labels" if condition == "true" else "shuffled control"
        ax.plot([r["selectivity"] for r in pts], [r["recall"] for r in pts],
                "o-", color=COLORS[condition], label=name, linewidth=2.0,
                markersize=5)
    ax.set_xscale("log")
    ax.set_ylim(0, 1.02)
    _style(ax, "Post-filtering only: the cost of real correlation",
           "selectivity (log)", f"recall@{rows[0]['k']}")
    ax.legend(fontsize=9, frameon=False, loc="lower right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"  -> {out_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default="results", help="directory holding the JSON")
    args = parser.parse_args()

    recall_path = os.path.join(args.results, "recall_cost.json")
    sel_path = os.path.join(args.results, "selectivity.json")
    made = False

    if os.path.exists(recall_path):
        with open(recall_path, encoding="utf-8") as handle:
            plot_recall_cost(json.load(handle),
                             os.path.join(args.results, "recall_vs_cost.png"))
        made = True
    if os.path.exists(sel_path):
        with open(sel_path, encoding="utf-8") as handle:
            plot_selectivity(json.load(handle),
                             os.path.join(args.results, "selectivity.png"))
        made = True

    labels_path = os.path.join(args.results, "labels.json")
    if os.path.exists(labels_path):
        with open(labels_path, encoding="utf-8") as handle:
            plot_labels(json.load(handle), os.path.join(args.results, "labels.png"))
        made = True

    if not made:
        print(f"No result files in {args.results}/. Run scripts/run_bench.py first.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
