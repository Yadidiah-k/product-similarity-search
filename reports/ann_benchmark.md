# Approximate nearest neighbour benchmark

Exact search scores every product. HNSW (Malkov & Yashunin, IEEE TPAMI 2020, arXiv:1603.09320) walks a layered neighbour graph instead. Recall counts a result as found when its exact score ties the k-th true neighbour, because some products have identical text. Latency is one query at a time on one CPU thread, as a request is served. Builds use all cores.

## Real catalogue: 29,529 MiniLM vectors, 384 dimensions

500 catalogue products as queries. HNSW: 16 links per node, build width 200. Build time 3.7 s, index 50 MB (raw vectors 45 MB).

| Method | k | Recall@k vs exact | Latency p50 / p95 (ms) |
|---|---|---|---|
| Exact (brute force) | 10 | 1.000 | 2.80 / 3.64 |
| HNSW, efSearch 16 | 10 | 0.969 | 0.06 / 0.10 |
| HNSW, efSearch 64 | 10 | 0.987 | 0.14 / 0.20 |
| HNSW, efSearch 256 | 10 | 0.997 | 0.47 / 0.61 |
| Exact (brute force) | 200 | 1.000 | 2.87 / 3.86 |
| HNSW, efSearch 64 | 200 | 0.777 | 0.22 / 0.40 |
| HNSW, efSearch 200 | 200 | 0.978 | 0.46 / 0.66 |
| HNSW, efSearch 256 | 200 | 0.984 | 0.55 / 0.72 |
| HNSW, efSearch 512 | 200 | 0.989 | 1.18 / 1.60 |
| HNSW as served (`nearest_rows`) | 200 | 0.984 | 0.58 / 0.80 |

### PCA before exact search

Vectors are projected to fewer dimensions, re-normalised, and searched exactly in the smaller space. Recall is against exact search on the full 384 dimensions.

| Dimensions | Variance kept | Recall@10 | Recall@200 | Latency p50 (ms) | Vectors (MB) |
|---|---|---|---|---|---|
| 64 | 74.2% | 0.757 | 0.750 | 0.35 | 8 |
| 128 | 88.7% | 0.855 | 0.820 | 0.87 | 15 |
| 256 | 98.5% | 0.898 | 0.842 | 1.98 | 30 |

## Scaling: synthetic catalogues

Each synthetic product is a real product vector plus Gaussian noise (sigma 0.03), renormalised, so the catalogue keeps the real clusters. 200 queries made the same way and not in the catalogue. HNSW at the served settings, efSearch 256.

| Products | Build (s) | Exact p50 (ms) | HNSW p50 (ms) | Speed-up | Recall@10 | Recall@200 |
|---|---|---|---|---|---|---|
| 100,000 | 20 | 8.91 | 0.67 | 13x | 0.999 | 0.978 |
| 300,000 | 77 | 27.87 | 0.78 | 36x | 1.000 | 0.968 |
| 1,000,000 | 271 | 139.50 | 1.37 | 102x | 1.000 | 0.974 |
