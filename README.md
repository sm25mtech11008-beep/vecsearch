# vecsearch

Approximate nearest neighbour search written from scratch in NumPy — HNSW, IVF, and the three ways to combine a vector search with a metadata filter.

The point isn't speed. It's Python; a C++ library will beat it by two orders of magnitude. The point is that the *algorithmic* win is real and measurable: on real Fashion-MNIST embeddings, in the same language, HNSW reaches **98% recall@10 while comparing against 1.1% of the dataset**. Everything here is measured against exact ground truth, and the benchmark harness reports hardware-independent distance counts alongside wall-clock throughput so the two can be told apart.

Nothing is imported from FAISS, hnswlib, or scikit-learn. The graph, the heaps, the clustering, and the filtering strategies are all implemented in this repository.

---

## Quick start

```bash
pip install -r requirements.txt
python examples/quickstart.py          # guided tour, ~1 minute
python -m pytest -q                    # 57 tests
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

### The correlation finding, checked on real metadata

The sweep above dials correlation with a knob, on synthetic blobs. The obvious
objection is that both the vectors and the attribute are manufactured, so the
effect could be an artefact of how they were manufactured. So here it is on real data.

**Fashion-MNIST** — 60,000 784-d images, a standard `ann-benchmarks` dataset
(`fashion-mnist-784-euclidean`), subsampled to 20,000 vectors. Every vector carries a
real class label (*Pullover*, *Sneaker*, *Bag*), which is genuine metadata genuinely
correlated with vector geometry rather than a number dialled in. The control is *the same
labels randomly permuted across points*: identical selectivity, identical class sizes,
only the link to geometry destroyed. That isolates a single variable, which the synthetic
knob cannot — the knob changes how the mask is *sampled*, so its two ends differ in more
than one respect.

How much correlation is present is measured rather than assumed. `mask_locality` reports
the fraction of a matching point's 10 nearest neighbours that also match, divided by the
filter's selectivity; 1.0 means "scattered exactly like a random subset would be".

```bash
python scripts/fetch_data.py fashion-mnist
python scripts/run_bench.py labels --fashion-mnist --n 20000 --queries 100 --out results/fashion-mnist
```

| Selectivity | locality | `post` real | `post` shuffled | `aware` real | `aware` shuffled |
|---|---|---|---|---|---|
| 1%  | 7.2x | 0.059 | 0.051 | 0.494 | 0.983 |
| 5%  | 6.5x | 0.208 | 0.317 | 0.691 | 1.000 |
| 10% | 6.4x | 0.268 | 0.624 | 0.720 | 1.000 |
| 25% | 3.0x | 0.406 | **0.994** | 0.762 | 1.000 |
| 50% | 1.8x | **0.664** | 0.998 | 1.000 | 1.000 |

![real labels versus a shuffled control](results/fashion-mnist/labels.png)

**The synthetic finding replicates.** With the correlation destroyed, post-filtering is
back to 0.994 recall by 25% selectivity. With the real labels intact it reaches only
0.664 even when the filter keeps half the dataset. The real numbers land close to what
the synthetic knob predicted at `correlation=0.9` — 0.406 against 0.352 at 25%, 0.664
against 0.600 at 50% — which is a reasonable retroactive defence of the knob.

**And a finding the synthetic sweep buried: predicate-aware traversal does not fix it
either.** ACORN-style traversal is the standard answer to post-filtering's collapse, and
on the shuffled control it earns that reputation — 1.000 recall everywhere above 1%
selectivity. On the real labels it plateaus at **0.72–0.76** across the whole middle of
the range. Walking through non-matching nodes keeps the graph connected, but when the
matching region is somewhere else entirely, connectivity was not the thing that was
broken. The synthetic `correlation=0.9` sweep shows the same plateau (0.741 / 0.750 /
0.755); it is simply not visible in a table that reports only post-filtering.

Locality falls as the filter widens — 7.2x at 1% down to 1.8x at 50% — because taking
more whole classes covers more of the space. That is exactly why the gap closes at the
right-hand end.

### Real vectors are easier than the hard synthetic case

The same 20,000 Fashion-MNIST vectors, unfiltered:

| Index | Setting | recall@10 | distances/query | speedup |
|---|---|---|---|---|
| Exhaustive | — | 1.000 | 20,000 | 1.0x |
| HNSW | `ef=8` | 0.977 | 220 | 90.9x |
| HNSW | `ef=32` | 0.999 | 375 | 53.4x |
| HNSW | `ef=128` | 1.000 | 782 | 25.6x |
| IVF | `n_probe=1` | 0.738 | 469 | 42.7x |
| IVF | `n_probe=2` | 0.941 | 904 | 22.1x |
| IVF | `n_probe=8` | 0.999 | 3,224 | 6.2x |

HNSW still dominates IVF — 0.977 recall for 220 distance computations against IVF's 0.941
for 904 — but both do far better here than on the 128-d uniform noise above, where HNSW
needed 2,454 distances to reach 0.925. Real image embeddings have the cluster structure
that uniform noise lacks. Worth stating plainly: **the hardest benchmark in this repo is
harder than the real data**, so the uniform-128d table is a pessimistic bound rather than
a flattering one.

---

## What's implemented

| Module | Contents |
|---|---|
| `hnsw.py` | Layered graph, exponential level assignment, greedy descent, beam search, diversity-preserving neighbour selection |
| `ivf.py` | Inverted file index over k-means cells, `n_probe` coarse quantiser |
| `kmeans.py` | Lloyd's algorithm with k-means++ seeding and empty-cluster re-seeding |
| `brute.py` | Exact search — the ground truth and the baseline |
| `filters.py` | The three filter strategies over a shared vector set |
| `metrics.py` | Filter-aware exact neighbours, recall@k, measured filter/geometry locality |
| `datasets.py` | Synthetic clusters, uniform (hard case), correlated attribute masks, real-label masks, SIFT `.fvecs` and Fashion-MNIST IDX loaders |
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

# Real data: download Fashion-MNIST into data/, then the real-label experiment
python scripts/fetch_data.py fashion-mnist
python scripts/run_bench.py all --fashion-mnist --n 20000 --out results/fashion-mnist

# Then plot whatever is in results/
python scripts/plot_results.py --results results
python scripts/plot_results.py --results results/fashion-mnist
```

Useful flags: `--data clusters` (well-separated blobs — easy, and both indexes saturate), `--m` / `--ef-construction` (graph quality; `--m 8` gives a more visible tradeoff curve on clustered data), `--sift path/to/sift` for real SIFT vectors from [corpus-texmex.irisa.fr](http://corpus-texmex.irisa.fr/).

Build cost is the constraint. Roughly 55 seconds for 5,000 vectors at 32 dimensions on a laptop — it's an interpreted graph construction with a Python-level loop per insertion. Start small. Both commands above write JSON into `results/`, so running one after the other leaves only the second one's file for that experiment.

---

## Limitations

Stated plainly, because they're the first thing an informed reader will ask about:

- **Scale.** Tested at 20,000 vectors, not millions. Real ANN benchmarks run at 1M–1B, where different bottlenecks (memory layout, cache behaviour, SIMD) dominate and the conclusions may not transfer.
- **Speed.** Build time is roughly 11 ms/vector. A C++ implementation is ~100× faster. Nothing here should be used in production; use FAISS or hnswlib.
- **No Product Quantization.** The natural next addition — compress vectors to 16 bytes via subspace codebooks, then use lookup tables for distances.
- **No deletions.** Removing from an HNSW graph without degrading connectivity is genuinely hard and isn't attempted.
- **Filter realism.** The Fashion-MNIST experiment closes part of this gap with real metadata, but a class label is a coarse, single-attribute predicate over ten balanced categories. Real workloads filter on conjunctions of many attributes with wildly uneven selectivity, which YFCC-100M's tags would exercise and ten balanced classes do not.

---

## References

The algorithms here are published work, implemented from their papers. Nothing in this repository is a novel algorithm; what's mine is the implementation, the benchmark harness, and the correlation experiment above.

- Malkov & Yashunin, *Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs* (2016) — [arXiv:1603.09320](https://arxiv.org/abs/1603.09320). HNSW, including the neighbour-selection heuristic (Algorithm 4).
- Jégou, Douze & Schmid, *Product Quantization for Nearest Neighbor Search* (2011) — the IVF structure.
- Patel et al., *ACORN: Performant and Predicate-Agnostic Search Over Vector Embeddings and Structured Data*, SIGMOD 2024 — [DOI](https://dl.acm.org/doi/10.1145/3654923). The predicate-aware traversal strategy.
- Chronis, Caminal, Papakonstantinou, Özcan & Ailamaki, *Filtered Vector Search: State-of-the-Art and Research Opportunities*, VLDB 2025 — [DOI](https://dl.acm.org/doi/10.14778/3750601.3750700). Framing of stable recall as the field's open objective.

## License

MIT
