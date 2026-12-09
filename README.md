# Product similarity search

Given a product from the Amazon India fashion catalogue (about 29,500 products, 2020), return the products a shopper would consider instead of it.

```python
from similarity.search import find_similar_products

find_similar_products(product_id: str, num_similar: int) -> list[str]
```

The same search is served over HTTP by a FastAPI service, packaged with a Dockerfile and Kubernetes manifests.

## How it works

```
product_id
   │
   ├─ 1. Retrieve   HNSW index over MiniLM text vectors → 200 nearest products
   ├─ 2. Filter     drop the product's own duplicates and the wrong gender/age group
   ├─ 3. Score      three signals for every candidate:
   │                  text       cosine of MiniLM vectors (name + category)
   │                  image      cosine of CLIP vectors of the product photo
   │                  attributes category, browsenode, fabric, colour, gender/age, price, weight
   ├─ 4. Fuse       reciprocal rank fusion: each signal ranks the candidates, ranks are combined
   ├─ 5. Collapse   keep one product per near-duplicate group
   └─ 6. Return     top num_similar product IDs
```

- **Offline** (`scripts/build_artifacts.py`): clean the data, extract attributes, group near-duplicates, embed text and photos, build the index. Everything the service needs is written to `artifacts/`.
- **Online** (`src/similarity/search.py`): loads the artifacts once and answers a query in a few milliseconds.
- **Unknown values are never treated as mismatches.** A missing photo or colour leaves that signal out instead of counting against the candidate.
- **If the filters leave too few results,** the pool widens from 200 up to 800.

### Attribute score

Each attribute that matches earns points: **rarity × importance**.

- **Rarity:** a match on a rare value is worth more than on a common one, measured as `-log(share of products with that value)`. Price and weight earn points for being close: full points when equal, zero at 4× apart.
- **Importance:** how much each attribute actually matters, learned from labelled pairs, then shrunk halfway towards equal so the labels can only nudge the weights. Multipliers range from 0.5× (brand, exact colour) to 1.8× (gender/age). See [`experiments/attribute_importance`](experiments/attribute_importance/README.md).
- **Score:** points earned ÷ points possible, counting only attributes known on both sides.

The extraction and the reason for each attribute are in [`docs/features.md`](docs/features.md). Near-duplicate grouping is in [`docs/duplicates.md`](docs/duplicates.md).

## Results

The dataset has no similarity labels, so an LLM judge scored 1,500 product pairs (100 queries × 15 candidates) on a 0–3 rubric: "would a shopper consider B instead of A?"

| Ranking | Precision@3 | NDCG@5 |
|---|---|---|
| Random order (filter only) | 0.771 | 0.780 |
| Text only | 0.883 | 0.894 |
| Image only | 0.890 | 0.874 |
| **Search as served** | **0.933** | **0.929** |

The full method, caveats and the design choices these numbers settled (brand removed from the embedding text, equal-vote fusion, pool of 200) are in [`docs/evaluation.md`](docs/evaluation.md). A run on 100 random catalogue queries is in [`reports/sample_queries.md`](reports/sample_queries.md).

## Bonus items

- **Approximate nearest neighbour search:** HNSW (Hierarchical Navigable Small World graphs) through FAISS. Each product is a node in a layered graph; a search starts in a sparse top layer and walks greedily down to denser layers, so it visits a tiny fraction of the catalogue. HNSW gives high recall at low latency without training, and new products can be added without a rebuild, which suits a catalogue that changes daily. Settings: 16 links per node, build width 200, search width 256 (`src/similarity/index.py`).
  > Malkov, Y. A., & Yashunin, D. A. (2018). Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 42(4), 824–836. [arXiv:1603.09320](https://arxiv.org/abs/1603.09320)
- **Multimodal:** product photos are embedded with CLIP ViT-B/32 and used as a separate ranking signal. On the judged pairs, image alone ranks about as well as text, and fusing both with attributes beats every single signal.

## Quick start

Requires Python 3.11. Put the dataset file from [Kaggle](https://www.kaggle.com/datasets/promptcloud/amazon-fashion-products-2020) in `data/`.

```bash
pip install -r requirements.txt
python scripts/build_artifacts.py --with-images
```

Building downloads the MiniLM and CLIP models and about 29,500 product photos, which takes a while. Without `--with-images`, set `SIM_USE_IMAGE_FEATURE=false` to serve with text and attributes only.

### Python

```bash
PYTHONPATH=src python -c "from similarity.search import find_similar_products; print(find_similar_products('<product_id>', 5))"
```

### API

```bash
pip install -r requirements-api.txt
PYTHONPATH=src uvicorn service.app:app --port 8000

curl "http://localhost:8000/find_similar_products?product_id=<product_id>&num_similar=5"
# ["877df98eed1ea392fa92d551806320ab", "094eb8954f899ae2ffeb26ad64939fc5", ...]
```

| Endpoint | Purpose |
|---|---|
| `GET /find_similar_products?product_id=&num_similar=` | Similar product IDs, most similar first. `num_similar` 1–50, default 10. |
| `GET /health` | The process is alive. |
| `GET /ready` | The artifacts are loaded and the service can answer searches. |
| `GET /metrics` | Prometheus metrics. |

An unknown `product_id` returns 404; a missing or out-of-range parameter returns 422. Interactive docs are at `/docs`.

### Docker

```bash
docker build -t product-similarity:1.0.0 .
docker run -p 8000:8000 product-similarity:1.0.0
```

The image holds only the artifact files the service loads, so build the artifacts first.

### Kubernetes

```bash
kubectl apply -f k8s/
```

A deployment of 3 replicas with startup, readiness and liveness probes, a service, a config map, a horizontal autoscaler and a disruption budget. Push the image to a registry the cluster can pull from, and update `image:` in `k8s/deployment.yaml`.

### Capacity and behaviour under load

A search takes about 2 ms of CPU, so it runs directly on the event loop. Running it in worker threads was slower: with 1 CPU the threads fought over the interpreter lock and the CPU quota, and throughput fell as concurrency rose. Measured with k6 on a 1-CPU container on a laptop, back to back: 206 to 232 requests per second with worker threads, 330 to 420 inline, with a client-side p99 under 120 ms at 16 concurrent users. The load was other background work on the same machine, so treat these as an order of magnitude, not a benchmark. A cluster serves more by adding pods: the autoscaler runs 3 to 30 pods on CPU.

Overload is handled by uvicorn's concurrency limit (`UVICORN_LIMIT_CONCURRENCY`, 64 in the image), which answers 503 beyond it, and by the autoscaler. A circuit breaker and retries are not used, because the service calls no other service at request time; callers can retry safely, since the endpoint is a read-only lookup. There is no queue, outbox or database for the same reason: the data is immutable files built offline, so any pod gives the same answer and a lost pod loses nothing. These would matter if the catalogue changed continuously.

### Observability and load testing

`/metrics` exposes request latency by route and status, requests in flight, search time, result cache hits and misses, products loaded, index load time, and process CPU and memory. The pod template carries Prometheus scrape annotations, and `observability/k8s/servicemonitor.yaml` is a ServiceMonitor for clusters that run the Prometheus operator.

```bash
docker compose up --build
```

starts the service on port 8000, Prometheus on 9090 (with four alert rules: service down, 5xx rate, slow searches, saturated pods) and Grafana on 3001 with a provisioned dashboard.

```bash
bash loadtest/run.sh 16 30s
```

drives the endpoint with k6 from its own container and prints the client's latency next to the service's own latency from `/metrics`. The server-side figure leaves out time a request waited before the service started on it, so compare the two.

## Configuration

Every setting can be overridden with an environment variable prefixed `SIM_` (`src/similarity/config.py`, `src/service/settings.py`). The main ones:

| Variable | Default | Meaning |
|---|---|---|
| `SIM_ARTIFACTS_DIR` | `artifacts` | Where the built files are |
| `SIM_USE_IMAGE_FEATURE` | `true` | Use CLIP photo vectors as a signal |
| `SIM_CANDIDATE_POOL_SIZE` | `200` | Products retrieved from the index per query |
| `SIM_MAX_SIMILAR_PRODUCTS` | `50` | Largest `num_similar` accepted |
| `SIM_IMPORTANCE_STRENGTH` | `0.5` | 0 is pure rarity, 1 trusts the learned importance fully |
| `SIM_API_CACHE_SIZE` | `4096` | Cached results in the API |
| `SIM_LOG_LEVEL` | `INFO` | Failed requests log at warning, successful ones at debug |
| `UVICORN_LIMIT_CONCURRENCY` | `64` | Open connections per pod before it answers 503 |

## Repository

| Path | What it holds |
|---|---|
| `src/similarity/` | The search library: cleaning, features, duplicates, embeddings, index, scoring, search |
| `src/service/` | The FastAPI service |
| `scripts/` | Build the artifacts, analyse features, run sample queries |
| `models/` | Learned attribute importance used in serving |
| `experiments/` | LLM-judge labels and the experiments behind the scoring choices |
| `docs/` | Features, duplicates and evaluation write-ups |
| `reports/` | Generated analysis and sample-query reports |
| `k8s/` | Kubernetes manifests |
| `observability/` | Prometheus config and alerts, Grafana dashboard, ServiceMonitor |
| `loadtest/` | k6 load test with server-side latency report |
| `docker-compose.yml` | The service with Prometheus and Grafana |

## Next steps

- **Real behaviour data:** clicks or "also viewed" to replace model-made labels, then an A/B test on click-through.
- **Harder labelled pools,** so small differences between methods become measurable.
- **Hybrid retrieval:** add BM25 keyword matching beside the vector index for exact terms such as style names.
- **A re-ranking model** over the top candidates once there are enough real labels.
- **Incremental updates:** embed and index new products as they arrive instead of rebuilding.
