# Product similarity search

Given a product from the Amazon India fashion catalogue (30,000 rows, Feb–Apr 2020), return the most similar products. The service retrieves candidates by text meaning, scores them on image, category, brand, colour, fabric, price and weight, and explains every score.

- **Part 1:** `find_similar_products(product_id, num_similar) -> List[str]` in [`src/similarity/search.py`](src/similarity/search.py)
- **Part 2:** FastAPI service ([`src/similarity/api.py`](src/similarity/api.py)), Docker image, Kubernetes manifests, OpenTelemetry, Prometheus, Grafana and Jaeger
- **Part 3:** HNSW approximate nearest-neighbour retrieval (Malkov & Yashunin, 2020) and CLIP image similarity, both measured against baselines

**Where to start reading:** `search.py` (the request path), `scoring.py` (how a candidate is scored), then `api.py`. Everything under `experiments/` and `reports/` is supporting evidence for the choices below.

## Quick start

```bash
pip install -r requirements.txt
unzip archive.zip -d data/                # the dataset from the assignment repo

python scripts/run_pipeline.py            # clean, dedupe, extract features -> artifacts/products.parquet
python scripts/build_text_embeddings.py   # all-MiniLM-L6-v2 vectors -> artifacts/text_embeddings.npy
python scripts/build_image_features.py    # optional: download images, CLIP vectors
python scripts/run_image_pipeline.py      # optional: join image features -> products_with_images.parquet
python scripts/build_hnsw_index.py        # HNSW index -> artifacts/text_hnsw.index

uvicorn app:app --port 8000               # open http://localhost:8000
```

Without the image steps, run with `SIM_PRODUCTS_TABLE_FILE=products.parquet SIM_USE_IMAGE_FEATURE=false`.

```bash
curl "localhost:8000/find_similar_products?product_id=26d41bdc1495de290bc8e6062d927729&num_similar=5"
```

| URL | What it is |
|---|---|
| `/` | Small web page: search a product, see similar products and why they match |
| `/docs` | Interactive API reference |
| `/find_similar_products` | The endpoint from the brief: a list of product IDs |
| `/explain_similar_products` | The same results with a per-feature score breakdown |
| `/products/{id}`, `/products/search`, `/products/lookup`, `/products/sample` | Catalogue lookups used by the page |
| `/health`, `/ready` | Liveness (process is up) and readiness (index is loaded) |

**Docker and the observability stack** (build `artifacts/` first, the image bakes them in):

```bash
docker compose up --build
```

API on `:8000`, Grafana on `:3000` (dashboard "Product similarity API"), Jaeger on `:16686`, Prometheus on `:9090`.

**Kubernetes:** `kubectl apply -f k8s/` (deployment with probes, service, configmap). The configmap points telemetry at an `otel-collector` service, which is not included in `k8s/`; without one the API keeps serving and the exporter logs retries.

## What the data looks like

Findings that shaped the design (full tables in [`reports/eda_results.md`](reports/eda_results.md)):

- **Duplicates.** 451 ASINs appear in 922 rows, the same product crawled twice. Without deduplication a product's top match is itself. 29,529 products remain.
- **Sparse attributes.** After cleaning: price 90%, brand 72% (excluding "Generic"), colour 29% (there is no colour field; it is extracted from the name), fabric 44%, real weight 20%. Any feature can be missing, so scoring has to handle missing values explicitly.
- **Weight is mostly placeholders.** 79% of rows hold 999999999. Exactly 4.54 g and 9.07 g are 0.01 lb and 0.02 lb converted to grams, also placeholders, and are removed.
- **The rating field is not an average of written reviews.** With one written review it still shows values like 4.4, and the gap to the review text grows with review count. It likely includes star-only ratings. I use `rating` and treat the parsed review count as a lower bound on how many opinions sit behind it. 7,795 products have a rating but no written review; they are kept and not treated as fake.
- **Generic names.** "BIBA Women's Straight Kurta" appears 70 times as different products at different prices. Text alone cannot separate them; price, colour and image have to.
- **Brands** are long-tailed (6,336 brands, 55% appear once) with spelling variants ("aruna fashions" and "arunafashions"), so brands are matched on a normalised key.
- `parent_category` is 83% one value and `best_seller_tag` is "Y" for 13 rows; neither is used.

## Design

```
query product
   │
   ├─ 1. retrieve   top 200 by text embedding (HNSW, cosine on L2-normalised vectors)
   ├─ 2. filter     drop candidates of an incompatible gender/age group (unknown is kept)
   ├─ 3. score      weighted sum of 8 feature similarities for each candidate
   ├─ 4. re-rank    + 0.05 × (adjusted rating − mean rating)
   └─ 5. collapse   one result per near-duplicate group
```

**Offline vs online.** Everything expensive (cleaning, embeddings, the index) runs once in `scripts/` and is saved to `artifacts/`. The API only loads those files. Serving never runs a model, so the API image ships without PyTorch.

**Why retrieve, then score.** Squashing every attribute into one vector would fix the weights at build time and make missing values hard to handle. Scoring the 200 retrieved candidates directly lets the weights live in config, lets each feature be skipped or filled when missing, and makes every result explainable (`/explain_similar_products`).

**Why rating is not a similarity feature.** A 4.8-rated saree and a 4.8-rated belt are not similar. Rating decides order among products that are already similar, as a small bonus. Products with no reviews get the mean rating, so a bonus of zero: they are never pushed down, which would stop new products from ever being shown (the cold-start problem).

**Why gender/age is a filter, not a score.** Some differences should rule a product out, not just lower its score. A women's kurti should never return men's shirts.

### Features

| Feature | How it is compared | Weight |
|---|---|---|
| Text meaning | Cosine of all-MiniLM-L6-v2 embeddings of name + brand + category | 0.40 |
| Image | Cosine of CLIP ViT-B/32 image embeddings | 0.60 |
| Category | Same browsenode 1.0, same child category 0.7, otherwise 0 | 0.15 |
| Brand | Exact match on normalised brand key | 0.10 |
| Colour | Same colour 1.0, same colour family 0.5 (navy and blue) | 0.10 |
| Fabric | Exact match | 0.05 |
| Price | exp(−\|Δ log price\| / 0.5): ₹200 vs ₹400 counts like ₹2,000 vs ₹4,000 | 0.15 |
| Weight | exp(−\|Δ log weight\| / 0.5), only when both weights are real | 0.05 |

The score is the weighted sum divided by the total weight of the features that are available. If the query itself lacks a feature (no colour in its name), that feature drops out and the other weights take its share. If only a candidate lacks it, the candidate gets the average score of the candidate pool for that feature (`missing_value_strategy = "pool_mean"`). That way a product is neither rewarded nor punished for missing data. On the page these filled-in values are drawn hatched.

Brand, category and colour use match or no match rather than learned embeddings: there are no labels to learn them from, and an exact match is easier to explain. One-hot vectors are not needed because candidates are scored directly.

All settings live in [`src/similarity/config.py`](src/similarity/config.py) and can be overridden with `SIM_` environment variables, which is how the same image runs locally and on Kubernetes.

## Evaluation

There are no similarity labels in the data. I used two kinds of evidence and want to be clear about what each one can show.

**1. Agreement metrics** ([`reports/evaluation_100q.md`](reports/evaluation_100q.md), 100 random queries, top 5):

| | text only | weighted, no image | weighted + image |
|---|---|---|---|
| Same browsenode @5 | 0.849 | 0.938 | 0.928 |
| Same child category @5 | 0.931 | 0.969 | 0.967 |
| Compatible gender/age @5 | 1.0 | 1.0 | 1.0 |
| Median \|log price gap\| | 0.183 | 0.049 | 0.062 |

These are partly circular: category and price are scoring features, so scoring on them was always going to raise agreement on them. They show the scorer does what it is told, not that results are better.

**2. Co-purchase labels.** The `other_items_customers_buy` field lists products bought alongside the query. The scorer never sees it, so it is an independent signal. On 4,000 queries with 95% paired bootstrap intervals ([`reports/embedding_model_comparison.md`](reports/embedding_model_comparison.md), [`reports/image_weight_confirmation.md`](reports/image_weight_confirmation.md)):

- Hand-weighted scoring without images is essentially level with text-only cosine (recall@10 0.350 vs 0.348).
- **Adding the image signal is a real gain.** The weight was tuned on a separate split, then checked on 3,000 fresh queries: every weight from 0.4 to 1.0 adds 2 to 2.5 points of recall@10, and the chosen 0.6 adds +0.022, interval [+0.014, +0.030] ([`reports/image_weight_confirmation.md`](reports/image_weight_confirmation.md)).
- A LightGBM ranker trained on co-purchase labels beats hand weights by about 3 points (0.380 vs 0.350 on a held-out half). It is not in the serving path: it was trained on one split, and the labels are a proxy (below). It is the clearest next step.
- bge-small-en-v1.5 retrieves about 2 points better than MiniLM at the same size, but compresses cosines into a narrow range, which hurts fixed weights (−0.016 with hand weights). Switching would mean retuning the weights.
- A label-reliability adjustment I tried made no measurable difference (0.000, interval ±0.001 on 12,356 queries).

**The caveat on co-purchase labels.** People buy trousers with shirts. Co-purchase mixes similar products with complementary ones, so it rewards "goes with" as well as "looks like". It is the best independent signal in the data, not a definition of similarity.

## Part 3: approximate nearest-neighbour search

Retrieval uses **HNSW** (Hierarchical Navigable Small World graphs) through FAISS:

> Y. A. Malkov and D. A. Yashunin, "Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs," *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 42(4), 824–836, 2020. [arXiv:1603.09320](https://arxiv.org/abs/1603.09320)

HNSW links every vector to its nearest neighbours in a layered graph. A search enters at the sparse top layer and greedily hops towards the query, dropping a layer each time it cannot get closer, so it visits a small fraction of the catalogue. Three settings control it:

- `M = 16`: links per node. More links, better recall, more memory.
- `efConstruction = 200`: how widely the build searches for good links.
- `efSearch = 256`: how many candidates a query keeps while searching. The service asks HNSW for **200** candidates, and FAISS does not raise `efSearch` to match: with a smaller value it returns fewer than 200 results and misses true neighbours deep in the pool. So `efSearch` is 256, not the 64 that looks sufficient in the top-10 benchmark below. [`scripts/check_hnsw_pool_recall.py`](scripts/check_hnsw_pool_recall.py) measures recall of the full 200-candidate pool for each setting.

From [`reports/ann_benchmark.md`](reports/ann_benchmark.md) (29,529 vectors, 384 dimensions):

| Variant | Recall@10 vs exact (tie-aware) | p50 latency | Index size |
|---|---|---|---|
| Exact, flat | 1.000 | 5.3 ms | 45 MB |
| HNSW, efSearch 64 | 0.987 | 0.13 ms | 50 MB |
| HNSW, efSearch 256 | 0.995 | 0.50 ms | 50 MB |
| PCA to 128 dims + exact | 0.847 | 1.2 ms | 15 MB |

"Tie-aware" counts a result as found when it has the same distance as a true neighbour, because several products have identical text.

**What this does and does not buy.** At 30,000 products exact search is already fast, and on the request path retrieval takes about 1 ms while scoring takes about 8 ms (measured with tracing, below). HNSW is not what makes this service fast today. It is what keeps retrieval roughly flat as the catalogue grows to millions, where exact search grows linearly. PCA was rejected: it saves memory but costs 15 points of recall.

**Multimodal.** CLIP image embeddings are compared per candidate pair and enter the weighted score. Text stays the retrieval signal. Retrieving the union of the text top 100 and image top 100 found 1.4 points more co-purchased products than the text top 200 ([`reports/embedding_model_comparison.md`](reports/embedding_model_comparison.md)); it is not yet in the serving path.

## Serving

- **API contract.** `api.py` depends only on a `ProductSearcher` protocol (`find_similar_products`, `explain_similar_products`), so the search internals can change without touching the API. Tests inject a fake searcher through `create_app(load_searcher=...)`.
- **Errors.** 404 for an unknown product, 422 for bad parameters, 503 until the index is loaded, 500 without internal details.
- **Overload.** Each pod caps concurrent searches (`SIM_MAX_CONCURRENT_REQUESTS`, default 32). Above that it answers **429 with `Retry-After`** immediately instead of queueing. A queue does not add capacity, it only adds waiting, and a search takes milliseconds. Scale out with more replicas instead. The web page retries 429s with backoff.
- **Timeouts.** A search slower than `SIM_REQUEST_TIMEOUT_SECONDS` (2 s) returns 504. The work finishes in the background and frees its slot.
- **Cache.** An LRU cache keyed by (product, count). The artifacts are immutable, so entries never go stale.

### Observability

[`src/similarity/telemetry.py`](src/similarity/telemetry.py) uses OpenTelemetry and exports over OTLP to a collector, which forwards traces to Jaeger and metrics to Prometheus.

- **Traces:** one span per request with child spans for `retrieve_candidates`, `image_similarity`, `score_candidates` and `collapse_near_duplicates`. The spans are added by wrapping the searcher's methods, so `search.py` has no telemetry code.
- **Metrics:** request latency histogram by route and status, cache hits and misses, requests shed (429) and timed out (504), requests in flight, index size and load time.
- **Logs:** JSON lines on stdout with `trace_id` and `span_id`, so a log line leads to its trace.

A trace of real requests (image feature off) shows where time goes: about 12 ms per request, of which scoring is about 8 ms and retrieval about 1 ms. The evaluation harness, with images on, reports a p50 of about 29 ms. Scoring 200 candidates in pandas is the bottleneck, not the index. Under 64 concurrent clients with a limit of 4, the service answered 47 requests and shed 253 with 429, with no errors. With the collector down, the API kept serving and the exporters retried in the background.

### Docker and Kubernetes

- Multi-stage `Dockerfile` on `python:3.11-slim`, running as a non-root user, with a healthcheck on `/ready`. `requirements-api.txt` holds only what serving needs.
- `k8s/deployment.yaml`: 2 replicas, rolling updates with no unavailable pods, read-only root filesystem, CPU and memory requests and limits. It uses a **startup probe** (wait for the index to load), a **readiness probe** (`/ready`, take a pod out of the load balancer) and a **liveness probe** (`/health`, restart a stuck process).

## Limitations and next steps

- **Learned ranking.** The LightGBM ranker is the largest measured gain. It needs a proper train/validation split and a check that it does not just learn "complementary".
- **Catalogue updates.** The index is rebuilt offline. The planned design is event-driven: product changes go to a Redis Streams consumer group, a worker embeds new products with the cleaning statistics saved from the last full build (fit once, transform each new row), appends to the index, and publishes a new artifact version that API pods hot-swap. HNSW cannot truly delete, so deletes become tombstones until a periodic rebuild.
- **Precomputing** the top 50 for every product (about 1.5 million IDs) would make the default request a lookup and remove the scoring cost.
- **Brand extraction.** Brands that only appear in the name ("United Colors of Benetton") are missing from the brand field and are not recovered.
- **Load testing** with a tool such as k6 to report throughput per pod, and an HPA (autoscaling) manifest.

## Repository layout

```
app.py                     entry point for `uvicorn app:app`
src/similarity/            library: cleaning pipeline, embeddings, ANN index, scoring, search, API, telemetry
src/similarity/static/     the web page served at /
scripts/                   offline builds, evaluation and benchmarks
experiments/               co-purchase evaluation harness, model and signal comparisons
reports/                   generated results referenced above
k8s/, observability/       deployment and monitoring config
```

## Note on tools

I used an AI coding assistant to speed up implementation and to run experiments. The design decisions, the evaluation approach and the conclusions are mine, and I have reviewed the code.
