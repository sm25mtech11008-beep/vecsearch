# vecsearch

Approximate nearest neighbour search written from scratch in NumPy — HNSW, IVF, and the three ways to combine a vector search with a metadata filter.

The point isn't speed. It's Python; a C++ library will beat it by two orders of magnitude. The point is that the *algorithmic* win is real and measurable: on the same data, in the same language, HNSW reaches **95% recall@10 while comparing against 4% of the dataset**. Everything here is measured against exact ground truth, and the benchmark harness reports hardware-independent distance counts alongside wall-clock throughput so the two can be told apart.

Nothing is imported from FAISS, hnswlib, or scikit-learn. The graph, the heaps, the clustering, and the filtering strategies are all implemented in this repository.

---

## Quick start

```bash
pip install -r requirements.txt
python examples/quickstart.py          # guided tour, ~1 minute
python -m pytest -q                    # 41 tests
```

```python
import numpy as np
from vecsearch import HNSWIndex, make_clusters, exact_neighbors, recall_at_k

data = make_clusters(n=5000, dim=64, seed=0)
index = HNSWIndex(m=16, ef_construction=100, seed=0).add(data.vectors)

result = index.search(data.queries[0], k=10, ef=64)
print(result.labels)          # ids of the 10 nearest
print(result.n_distances)     # how many comparisons that took

truth = exact_neighbors(data.vectors, data.queries[:1], k=10)
print(recall_at_k(result, truth[0]))
```

Filtered search takes a boolean mask and a strategy:

```python
from vecsearch import FilteredSearcher, attribute_mask

mask = attribute_mask(data.cluster_ids, selectivity=0.01, correlation=0.0, seed=0)
searcher = FilteredSearcher(data.vectors, graph=index)

searcher.search(data.queries[0], k=10, mask=mask, strategy="aware")
```

---

## Results

### Recall is bought with distance computations

8,000 unstructured Gaussian vectors in 128 dimensions — the hard case, where a graph has no cluster structure to navigate by. `k=10`, `m=16`, `ef_construction=100`, 60 queries.

```bash
python scripts/run_bench.py recall --n 8000 --dim 128 --data uniform --queries 60
```

| Index | Setting | recall@10 | distances/query | speedup |
|---|---|---|---|---|
| Exhaustive | — | 1.000 | 8,000 | 1.0× |
| HNSW | `ef=8` | 0.373 | 413 | 19.4× |
| HNSW | `ef=32` | 0.650 | 909 | 8.8× |
| HNSW | `ef=64` | 0.808 | 1,496 | 5.3× |
| HNSW | `ef=128` | 0.925 | 2,454 | 3.3× |
| HNSW | `ef=256` | 0.978 | 3,781 | 2.1× |
| IVF | `n_probe=1` | 0.048 | 133 | 60.1× |
| IVF | `n_probe=8` | 0.323 | 1,092 | 7.3× |
| IVF | `n_probe=16` | 0.533 | 2,192 | 3.6× |
| IVF | `n_probe=32` | 0.783 | 4,322 | 1.9× |

**HNSW dominates IVF on unstructured data.** At an equal budget of roughly 2,200–2,450 distance computations, HNSW returns 0.925 recall and IVF returns 0.533. Cell-based partitioning depends on the data actually having cells; when it doesn't, the nearest centroid says very little about where the nearest neighbours are. Graph traversal degrades gracefully instead.

On easy data the picture inverts and both saturate — on 5,000 clustered 32-d vectors, HNSW reaches 0.952 recall at just 221 distances (22.6×) and is exact by `ef=32`, while IVF is competitive throughout. Benchmarking only on well-separated clusters would have hidden the difference entirely, which is roughly the complaint the 2025 filtered-ANN benchmarking literature makes about evaluating on SIFT.

### Filters break the graph

Now with a metadata predicate, on 5,000 clustered 32-d vectors. Ground truth is recomputed under each filter, so recall measures the filtered answer and not the unfiltered one.

```bash
python scripts/run_bench.py selectivity --n 5000 --dim 32 --data clusters --queries 60
```

**Filter uncorrelated with vector geometry** (matches scattered uniformly):

| Selectivity | `pre` recall | `post` recall | `aware` recall | `pre` dists | `post` dists | `aware` dists |
|---|---|---|---|---|---|---|
| 0.1% | 1.000 | **0.007** | 0.403 | 5 | 361 | 2,104 |
| 0.5% | 1.000 | **0.043** | 0.828 | 25 | 361 | 2,104 |
| 1% | 1.000 | **0.072** | 0.983 | 50 | 361 | 2,104 |
| 5% | 1.000 | 0.348 | 1.000 | 250 | 361 | 2,065 |
| 10% | 1.000 | 0.682 | 1.000 | 500 | 361 | 1,222 |
| 25% | 1.000 | 0.992 | 1.000 | 1,250 | 361 | 387 |
| 50% | 1.000 | 1.000 | 1.000 | 2,500 | 361 | 375 |

Post-filtering returns **0.7% recall at 0.1% selectivity**. The graph walk navigates to the true nearest neighbours, discovers they're the wrong category, and discards them. Predicate-aware traversal recovers recall to 0.983 at 1% selectivity, and pays for it with roughly 6× the distance computations.

Note also where each strategy *wins on cost*. Exhaustive pre-filtering is the cheapest option below about 10% selectivity (50 distances at 1%, versus 361 for post and 2,104 for aware) and the most expensive above it. There is a genuine crossover, and it sits where the number of matching vectors passes the number a graph walk would visit anyway.

### The correlation finding

Most filtered-ANN papers attach *random* attributes to their vectors. Real metadata isn't random — photos tagged "beach" cluster together in embedding space. Re-running the sweep with the filter correlated to vector geometry (`correlation=0.9`) changes the picture materially:

| Selectivity | `post` recall (uncorrelated) | `post` recall (correlated) |
|---|---|---|
| 1% | 0.072 | 0.175 |
| 5% | 0.348 | 0.295 |
| 10% | 0.682 | 0.347 |
| 25% | 0.992 | **0.352** |
| 50% | 1.000 | **0.600** |

Uncorrelated, post-filtering recovers to near-perfect recall by 25% selectivity. Correlated, it **never recovers** — still 0.600 even when the filter keeps half the dataset. When matches are spatially clustered, the query's own neighbourhood can lie entirely inside a region the filter excludes, and no amount of widening the beam helps.

This is why the `correlation` parameter exists in `attribute_mask`, and it's the part of this repo I'd point at first.

One caveat, found by re-running the sweep on the unstructured 128-d data: **the correlation effect only appears when the data has real cluster structure.** On uniform noise, post-filter recall is 0.732 at 25% selectivity regardless of whether correlation is 0.0 or 0.9, because the "clusters" the filter correlates with are k-means artefacts rather than genuine structure. The finding above is a statement about clustered data — which is what real embeddings look like — not a universal one.

---

## What's implemented

| Module | Contents |
|---|---|
| `hnsw.py` | Layered graph, exponential level assignment, greedy descent, beam search, diversity-preserving neighbour selection |
| `ivf.py` | Inverted file index over k-means cells, `n_probe` coarse quantiser |
| `kmeans.py` | Lloyd's algorithm with k-means++ seeding and empty-cluster re-seeding |
| `brute.py` | Exact search — the ground truth and the baseline |
| `filters.py` | The three filter strategies over a shared vector set |
| `metrics.py` | Filter-aware exact neighbours, recall@k |
| `datasets.py` | Synthetic clusters, uniform (hard case), correlated attribute masks, SIFT `.fvecs` loaders |
| `bench.py` | Sweep harness, JSON output |

---

## Design decisions worth explaining

**`heapq`, not a hand-rolled heap.** HNSW's beam search needs a min-heap for the frontier and a max-heap of size `ef` for results. Python's `heapq` is a binary heap; the result set stores negated distances to invert it. Reimplementing a heap in Python would be slower and would be reinventing the standard library — the understanding is in using two heaps of opposite orientation, not in rewriting `siftup`.

**One BLAS call in the neighbour heuristic.** Profiling the first working version showed `_select_neighbors` accounting for **77% of build time**, issuing 445,000 tiny NumPy calls for a 1,200-vector index — all call overhead, no arithmetic. Computing the entire candidate-to-candidate distance matrix up front turns those into a single matrix product. It performs strictly *more* arithmetic and is 4.4× faster overall. An intermediate attempt that batched over all candidates was 3× *slower* than the naive version, because it computed distances for candidates the early-exit never examined.

**Distance counts, not just timings.** Wall-clock throughput depends on the machine, on NumPy's build, and on what else is running. Counting vector comparisons isolates the algorithmic win, which is the actual claim being made.

**Filter-aware ground truth.** Recall for a filtered query is computed against the exact neighbours *within* the filter. Grading against unfiltered ground truth would make every strategy look broken.

---

## Running the benchmarks

```bash
# Recall/cost curves for HNSW and IVF, on the hard case
python scripts/run_bench.py recall --n 8000 --dim 128 --data uniform --queries 60

# Filter strategy vs selectivity, at two correlation levels
python scripts/run_bench.py selectivity --n 5000 --dim 32 --data clusters --queries 60

# Then plot whatever is in results/
python scripts/plot_results.py --results results
```

Useful flags: `--data clusters` (well-separated blobs — easy, and both indexes saturate), `--m` / `--ef-construction` (graph quality; `--m 8` gives a more visible tradeoff curve on clustered data), `--sift path/to/sift` for real SIFT vectors from [corpus-texmex.irisa.fr](http://corpus-texmex.irisa.fr/).

Build cost is the constraint. Roughly 55 seconds for 5,000 vectors at 32 dimensions on a laptop — it's an interpreted graph construction with a Python-level loop per insertion. Start small. Both commands above write JSON into `results/`, so running one after the other leaves only the second one's file for that experiment.

---

## Limitations

Stated plainly, because they're the first thing an informed reader will ask about:

- **Scale.** This is tested at thousands of vectors, not millions. Real ANN benchmarks run at 1M–1B, where different bottlenecks (memory layout, cache behaviour, SIMD) dominate and the conclusions may not transfer.
- **Speed.** Build time is roughly 11 ms/vector. A C++ implementation is ~100× faster. Nothing here should be used in production; use FAISS or hnswlib.
- **No Product Quantization.** The natural next addition — compress vectors to 16 bytes via subspace codebooks, then use lookup tables for distances.
- **No deletions.** Removing from an HNSW graph without degrading connectivity is genuinely hard and isn't attempted.
- **Synthetic filters.** The attribute masks are generated, not real metadata. The correlation knob is an attempt to close that gap, not a substitute for it — a proper evaluation would use YFCC-100M with its real tags.

---

## References

The algorithms here are published work, implemented from their papers. Nothing in this repository is a novel algorithm; what's mine is the implementation, the benchmark harness, and the correlation experiment above.

- Malkov & Yashunin, *Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs* (2016) — [arXiv:1603.09320](https://arxiv.org/abs/1603.09320). HNSW, including the neighbour-selection heuristic (Algorithm 4).
- Jégou, Douze & Schmid, *Product Quantization for Nearest Neighbor Search* (2011) — the IVF structure.
- Patel et al., *ACORN: Performant and Predicate-Agnostic Search Over Vector Embeddings and Structured Data*, SIGMOD 2024 — [DOI](https://dl.acm.org/doi/10.1145/3654923). The predicate-aware traversal strategy.
- Chronis, Caminal, Papakonstantinou, Özcan & Ailamaki, *Filtered Vector Search: State-of-the-Art and Research Opportunities*, VLDB 2025 — [DOI](https://dl.acm.org/doi/10.14778/3750601.3750700). Framing of stable recall as the field's open objective.

## License

MIT
