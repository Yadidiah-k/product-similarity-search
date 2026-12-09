# ANN and PCA benchmark

> Measured on an earlier build of the text vectors: the same MiniLM model and HNSW settings, with the brand still in the embedding text. Produced by `scripts/benchmark_ann.py` on the `main` branch. The relative numbers (HNSW against exact search and PCA) are what this report is for.

2000 random queries for recall against the exact 384-d top 10; latency over 500 single queries; co-purchase columns use all 12356 queries that have co-purchase targets.

| variant | recall@10 vs exact 384-d | tie-aware recall@10 | co-purchase targets in top 10 | co-purchase targets in top 200 | latency p50 ms | latency p95 ms | index MB |
|---|---|---|---|---|---|---|---|
| exact flat 384-d | 0.989 | 1 | 0.345 | 0.688 | 5.344 | 6.728 | 45.4 |
| HNSW M=16 efConstruction=200 efSearch=16 | 0.911 | 0.962 | 0.344 | 0.679 | 0.066 | 0.103 | 49.6 |
| HNSW M=16 efConstruction=200 efSearch=64 | 0.937 | 0.987 | 0.344 | 0.679 | 0.134 | 0.183 | 49.6 |
| HNSW M=16 efConstruction=200 efSearch=256 | 0.944 | 0.995 | 0.344 | 0.68 | 0.496 | 0.674 | 49.6 |
| HNSW M=32 efConstruction=200 efSearch=16 | 0.909 | 0.98 | 0.344 | 0.684 | 0.067 | 0.095 | 53.4 |
| HNSW M=32 efConstruction=200 efSearch=64 | 0.923 | 0.992 | 0.344 | 0.684 | 0.167 | 0.244 | 53.4 |
| HNSW M=32 efConstruction=200 efSearch=256 | 0.926 | 0.995 | 0.344 | 0.684 | 0.799 | 1.107 | 53.4 |
| PCA 64-d (variance kept 71.7%) + exact | 0.724 | 0.74 | 0.323 | 0.67 | 0.707 | 1.069 | 7.6 |
| PCA 128-d (variance kept 87.5%) + exact | 0.829 | 0.847 | 0.339 | 0.688 | 1.173 | 1.721 | 15.1 |
| PCA 256-d (variance kept 98.3%) + exact | 0.872 | 0.888 | 0.346 | 0.693 | 2.049 | 2.528 | 30.2 |
| PCA 128-d whitened (variance kept 87.5%) + exact | 0.72 | 0.738 | 0.338 | 0.672 | 1.104 | 1.216 | 15.1 |
| PCA 128-d + HNSW M=16 efSearch=64 | 0.789 | 0.837 | 0.337 | 0.679 | 0.1 | 0.131 | 19.4 |
| PCA 128-d + HNSW M=16 efSearch=256 | 0.793 | 0.84 | 0.337 | 0.679 | 0.394 | 0.508 | 19.4 |

HNSW build time (seconds)

| variant | seconds |
|---|---|
| exact flat 384-d | 0 |
| HNSW M=16 efConstruction=200 | 6.3 |
| HNSW M=32 efConstruction=200 | 4.2 |