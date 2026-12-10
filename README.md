<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./docs/assets/banner-dark.svg" />
  <img alt="Product similarity search — multimodal retrieval, HNSW, rank fusion, FastAPI" src="./docs/assets/banner-light.svg" />
</picture>

<p align="center">
  <a href="docs/evaluation.md"><img src="https://img.shields.io/badge/precision@3%20(no%20labels%20used)-0.920-2547E6?style=flat-square&labelColor=1b1a16" alt="precision at 3 without learned weights: 0.920" /></a>
  <a href="reports/ann_benchmark.md"><img src="https://img.shields.io/badge/hnsw%20pool%20recall-98.4%25-2547E6?style=flat-square&labelColor=1b1a16" alt="HNSW pool recall 98.4%" /></a>
  <a href="docs/performance.md"><img src="https://img.shields.io/badge/kind%20cluster-0%20failures%20in%20204k%20requests-2547E6?style=flat-square&labelColor=1b1a16" alt="0 failures in 204k requests" /></a>
  <br />
  <img src="https://img.shields.io/badge/python-3.11-1b1a16?style=flat-square" alt="python 3.11" />
  <img src="https://img.shields.io/badge/fastapi-1b1a16?style=flat-square" alt="fastapi" />
  <img src="https://img.shields.io/badge/faiss%20·%20hnsw-1b1a16?style=flat-square" alt="faiss hnsw" />
  <img src="https://img.shields.io/badge/minilm%20·%20clip-1b1a16?style=flat-square" alt="minilm and clip" />
  <img src="https://img.shields.io/badge/docker%20·%20kubernetes-1b1a16?style=flat-square" alt="docker and kubernetes" />
  <img src="https://img.shields.io/badge/prometheus%20·%20grafana-1b1a16?style=flat-square" alt="prometheus and grafana" />
</p>

Given a product from the Amazon India fashion catalogue (about 29,500 products, 2020), return the products a
shopper would consider **instead of** it. Retrieval runs on text vectors through an HNSW index; every candidate is
then ranked by text, photo and attributes, and the three rankings are fused.

```python
from similarity.search import find_similar_products

find_similar_products(product_id: str, num_similar: int) -> list[str]
```

The same search is served over HTTP by a FastAPI service, packaged with a Dockerfile and Kubernetes manifests.

| Brief | Where it lives |
|---|---|
| **Part 1** · `find_similar_products` | [`src/similarity/search.py`](src/similarity/search.py) |
| **Part 2** · FastAPI `GET /find_similar_products`, Docker, Kubernetes | [`src/service/`](src/service/) · [`Dockerfile`](Dockerfile) · [`k8s/`](k8s/) |
| **Part 3** · vector search, with the paper | HNSW through FAISS · [§04](#04--approximate-nearest-neighbour-search) · [`reports/ann_benchmark.md`](reports/ann_benchmark.md) |
| **Optional** · multimodal text + image, configurable weights, fallbacks | MiniLM + CLIP · [§02](#02--scoring) |
| **Design decisions and trade-offs** | [§08](#08--design-decisions-and-trade-offs) |
| **Tests** | [`tests/`](tests/) · `pytest`, no data needed |

---

### §01 · how it works

Everything expensive runs once, offline. The service only loads the files and searches.

**Offline** · `scripts/build_artifacts.py` writes everything the service needs to `artifacts/`

```mermaid
flowchart LR
    RAW[("30,000 rows<br/>ldjson")] --> CLEAN["clean<br/>dedupe by ASIN"]
    CLEAN --> FEAT["extract attributes<br/>colour · fabric · gender/age"]
    FEAT --> DUP["group<br/>near-duplicates"]
    DUP --> TXT["MiniLM vectors<br/>name + category"]
    DUP --> IMG["CLIP vectors<br/>product photo"]
    TXT --> HNSW["HNSW index"]
    HNSW --> ART[("artifacts/<br/>29,529 products")]
    IMG --> ART
    classDef key stroke:#2547E6,stroke-width:2px
    class HNSW key
```

**Online** · `find_similar_products` answers in a few milliseconds

```mermaid
flowchart TB
    Q(["product_id"]) --> RET["1 · retrieve<br/>200 nearest by text, from HNSW"]
    RET --> FIL["2 · filter<br/>own duplicates · wrong gender/age"]
    FIL -. "too few left: widen pool 200 → 800" .-> RET
    FIL --> T["text<br/>MiniLM cosine"]
    FIL --> I["image<br/>CLIP cosine"]
    FIL --> A["attributes<br/>rarity × importance"]
    T --> FUSE["3 · rank fusion"]
    I --> FUSE
    A --> FUSE
    FUSE --> COL["4 · one per duplicate group"]
    COL --> OUT(["top num_similar ids"])
    classDef key stroke:#2547E6,stroke-width:2px
    class RET,FUSE key
```

- **Unknown values are never treated as mismatches.** A missing photo or colour leaves that signal out instead of counting against the candidate.
- **If the filters leave too few results,** the pool widens from 200 up to 800.
- **Rating only breaks ties.** A well-rated product is not more similar, just more popular, so rating doesn't enter the similarity score. It's shrunk towards the catalogue average (`(10 × average + n × rating) / (10 + n)`) so a single 5-star review doesn't beat 500 reviews at 4.4.

---

### §02 · scoring

Text cosines, image cosines and attribute scores live on different scales, so each signal **ranks** the candidates
and the ranks are combined with reciprocal rank fusion: `score = Σ weight / (60 + rank)`.

```mermaid
flowchart LR
    C["candidate"] --> RT["text rank"]
    C --> RI["image rank"]
    C --> RA["attribute rank"]
    RT -- "1 / (60 + rank)" --> S(("Σ"))
    RI -- "1 / (60 + rank)" --> S
    RA -- "1 / (60 + rank)" --> S
    S --> F["fused score<br/>ties → adjusted rating"]
    classDef key stroke:#2547E6,stroke-width:2px
    class S key
```

- **Configurable weights.** `SIM_FUSION_WEIGHT_TEXT`, `_IMAGE`, `_ATTRIBUTES`, default 1 each. Giving attributes more weight was tested and gave no reliable gain, so the defaults are equal.
- **Fallbacks.** A signal that is unknown for a candidate gives it the middle rank; a signal unknown for the whole query is left out; `SIM_USE_IMAGE_FEATURE=false` serves with text and attributes only.

**Attribute score.** Each attribute that matches earns points: **rarity × importance**.

- **Rarity:** a match on a rare value is worth more than on a common one, measured as `-log(share of products with that value)`. Price and weight earn points for being close: full points when equal, zero at 4× apart.
- **Importance:** how much each attribute actually matters, learned from labelled pairs, then shrunk halfway towards equal so the labels can only nudge the weights. Multipliers range from 0.5× (brand, exact colour) to 1.8× (gender/age). See [`experiments/attribute_importance`](experiments/attribute_importance/README.md).
- **Score:** points earned ÷ points possible, counting only attributes known on both sides.

The extraction and the reason for each attribute are in [`docs/features.md`](docs/features.md). Near-duplicate grouping is in [`docs/duplicates.md`](docs/duplicates.md).

---

### §03 · results

The dataset has no similarity labels, so an LLM judge scored 1,500 product pairs (100 queries × 15 candidates) on a
0–3 rubric: *"would a shopper consider B instead of A?"*

```mermaid
%%{init: {"themeVariables": {"xyChart": {"plotColorPalette": "#2547E6"}}}}%%
xychart-beta
    title "Precision@3 on 1,500 judged pairs"
    x-axis ["random order", "text only", "image only", "search, rarity only", "search as served"]
    y-axis "precision@3" 0.7 --> 1.0
    bar [0.771, 0.883, 0.890, 0.920, 0.933]
```

| Ranking | Precision@3 | NDCG@5 |
|---|---|---|
| Random order (filter only) | 0.771 | 0.780 |
| Text only | 0.883 | 0.894 |
| Image only | 0.890 | 0.874 |
| **Search, rarity weights only (no labels used)** | **0.920** | **0.919** |
| Search as served (in-sample) | 0.933 | 0.929 |

The served attribute weights were learned from these same labels, so 0.933 is an in-sample number. The rarity-only
search uses no labels at all, so **0.920 is the fair figure**; the learned weights add a little on top of it.

The full method, caveats and the design choices these numbers settled (brand removed from the embedding text,
equal-vote fusion, pool of 200) are in [`docs/evaluation.md`](docs/evaluation.md). A run on 100 random catalogue
queries is in [`reports/sample_queries.md`](reports/sample_queries.md).

---

### §04 · approximate nearest neighbour search

**HNSW** (Hierarchical Navigable Small World graphs) through FAISS. Each product is a node in a layered graph; a
search starts in a sparse top layer and walks greedily down to denser layers, so it visits a tiny fraction of the
catalogue. HNSW gives high recall at low latency without training, and new products can be added without a rebuild,
which suits a catalogue that changes daily. Settings: 16 links per node, build width 200, search width 256
([`src/similarity/index.py`](src/similarity/index.py)).

> Malkov, Y. A., & Yashunin, D. A. (2020). Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 42(4), 824–836. [arXiv:1603.09320](https://arxiv.org/abs/1603.09320)

```mermaid
%%{init: {"themeVariables": {"xyChart": {"plotColorPalette": "#C2452D, #2547E6"}}}}%%
xychart-beta
    title "Query latency (ms, p50, one CPU thread) as the catalogue grows"
    x-axis ["100k products", "300k products", "1M products"]
    y-axis "milliseconds" 0 --> 150
    line [8.9, 27.9, 139.5]
    line [0.67, 0.78, 1.37]
```

<sub>Rust line: exact search, which grows with the catalogue. Blue line: HNSW, which stays near 1 ms (102× faster at 1M). The x-axis is evenly spaced, not to scale.</sub>

- **Measured** ([`reports/ann_benchmark.md`](reports/ann_benchmark.md), one CPU thread per query): on the 29,529 real vectors, the served settings find 98.4% of the true 200-product candidate pool and 99.7% of the true top 10 (counting ties), in 0.6 ms per query instead of 2.9 ms for exact search. Search width matters for the pool: at 64 it finds 98.7% of the top 10 but only 77.7% of the top 200.
- **Scaling.** On synthetic catalogues built from the real vectors, exact search grows with the catalogue (8.9 ms at 100,000 products, 140 ms at 1,000,000) while HNSW stays near 1 ms (0.7 to 1.4 ms) with 97% to 98% of the true top 200. At today's size retrieval is under 1 ms either way and scoring the candidates takes most of a request; HNSW is what keeps retrieval flat as the catalogue grows.
- **Dimensionality reduction was tested and rejected.** PCA to 128 dimensions kept 85.5% of the true top 10 and 82.0% of the true top 200, and the index is small enough (about 50 MB) not to need it. t-SNE only makes 2-D pictures for inspection; it can't place a new product in an existing map, so it can't serve a search.
- **Multimodal.** Product photos are embedded with CLIP ViT-B/32 and used as a separate ranking signal. On the judged pairs, image alone ranks about as well as text, and fusing both with attributes beats every single signal.

---

### §05 · quick start

**Tests** need no dataset or build. They run on a made-up 14-product catalogue in under a second:

```bash
pip install -r requirements-dev.txt
pytest
```

They cover the API (200, 404, 422, 503, metrics), the gender/age filter, duplicate collapsing, the widening pool,
rating tie-breaks and the scoring maths.

**Full build.** Requires Python 3.11. Put the dataset file from [Kaggle](https://www.kaggle.com/datasets/promptcloud/amazon-fashion-products-2020) in `data/`.

```bash
pip install -r requirements.txt
python scripts/build_artifacts.py --with-images
```

Building downloads the MiniLM and CLIP models and about 29,500 product photos. The text-only part takes about five
minutes on a laptop CPU; the photos take longer, mostly downloading. To skip them, run `build_artifacts.py` without
`--with-images` and set `SIM_USE_IMAGE_FEATURE=false` to serve with text and attributes only.

**Python**

```bash
PYTHONPATH=src python -c "from similarity.search import find_similar_products; print(find_similar_products('<product_id>', 5))"
```

**API**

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
| `GET /metrics` | Prometheus metrics: request counts and latency, search time, cache hits. |

```mermaid
sequenceDiagram
    autonumber
    participant C as client
    participant A as FastAPI
    participant L as LRU cache
    participant S as SimilaritySearch
    C->>A: GET /find_similar_products?product_id&num_similar
    alt artifacts still loading
        A-->>C: 503
    else missing or out-of-range parameter
        A-->>C: 422
    else valid request
        A->>L: (product_id, num_similar)
        alt cache hit
            L-->>A: ids
        else cache miss
            A->>S: find_similar_products
            S-->>A: ids, or ProductNotFoundError
        end
        A-->>C: 200 [ids] · or 404 for an unknown product
    end
```

An unknown `product_id` returns 404; a missing or out-of-range parameter returns 422; a search before the artifacts
have loaded returns 503. Interactive docs are at `/docs`.

---

### §06 · deploy

```bash
docker build -t product-similarity:1.0.0 .
docker run -p 8000:8000 product-similarity:1.0.0
```

The image copies whatever is in `artifacts/`, so build the artifacts first. For a text-only build (no
`--with-images`), run it with images turned off:

```bash
docker run -p 8000:8000 -e SIM_USE_IMAGE_FEATURE=false product-similarity:1.0.0
```

```bash
kubectl apply -f k8s/
```

```mermaid
flowchart LR
    U(["clients"]) --> SVC["Service<br/>routes to ready pods"]
    SVC --> DEP
    subgraph DEP["Deployment · 3 → 30 pods"]
        direction TB
        P1["pod · uvicorn + artifacts<br/>startup · readiness · liveness probes"]
        P2["pod"]
        P3["pod · …"]
    end
    HPA["HorizontalPodAutoscaler<br/>scales on CPU"] -. scales .-> DEP
    PDB["PodDisruptionBudget<br/>keeps at least 2 pods up"] -. guards .-> DEP
    DEP -- "/metrics" --> PROM["Prometheus<br/>4 alert rules"]
    PROM --> G["Grafana dashboard"]
    classDef key stroke:#2547E6,stroke-width:2px
    class SVC,HPA key
```

A deployment of 3 replicas with startup, readiness and liveness probes, a service, a config map, a horizontal
autoscaler and a disruption budget. Push the image to a registry the cluster can pull from, and update `image:` in
`k8s/deployment.yaml`.

<details>
<summary><b>Trying it on a local cluster (kind)</b> · 0 failures in 204,103 requests during a rolling restart</summary>

<br />

`k8s/local/` runs the manifests on [kind](https://kind.sigs.k8s.io/), a Kubernetes cluster inside Docker:

```bash
kind create cluster --name sim --config k8s/local/kind-cluster.yaml
docker build -t product-similarity:1.0.0 .
kind load docker-image product-similarity:1.0.0 --name sim
kubectl apply -f https://github.com/kubernetes-sigs/metrics-server/releases/latest/download/components.yaml
kubectl patch deployment metrics-server -n kube-system --type=json -p='[{"op":"add","path":"/spec/template/spec/containers/0/args/-","value":"--kubelet-insecure-tls"}]'
kubectl apply -f k8s/
```

The autoscaler needs metrics-server to read CPU, and the patch lets it talk to kind's self-signed kubelets. To load
the Service from inside the cluster, create the `k6-script` config map from `loadtest/k6.js` and a sample of ids, then
`kubectl apply -f k8s/local/k6-job.yaml`.

On a 2-worker kind cluster, 32 virtual users for 150 s drove the autoscaler from 3 to 15 pods. A rolling restart
during that run caused 0 failures in 204,103 requests (about 1,360 requests per second across the cluster, p99 93 ms).
The run exposed two bugs that `docker run` had not: Kubernetes cannot verify `runAsNonRoot` for a user given by name,
so the image now runs as the numeric user 10001, and the default 1 s probe timeout failed under load, so the probes
now allow 3 s (readiness) and 5 s (liveness). Pod disruption and node loss were not tested.

</details>

<details>
<summary><b>Capacity and behaviour under load</b></summary>

<br />

A search takes about 2 ms of CPU, so it runs directly on the event loop. Running it in worker threads was slower:
with 1 CPU the threads fought over the interpreter lock and the CPU quota, and throughput fell as concurrency rose.
Measured with k6 on a 1-CPU container on a laptop, back to back: 206 to 232 requests per second with worker threads,
330 to 420 inline, with a client-side p99 under 120 ms at 16 concurrent users. The load was other background work on
the same machine, so treat these as an order of magnitude, not a benchmark. A cluster serves more by adding pods: the
autoscaler runs 3 to 30 pods on CPU.

Overload is handled by uvicorn's concurrency limit (`UVICORN_LIMIT_CONCURRENCY`, 64 in the image), which answers 503
beyond it, and by the autoscaler. A circuit breaker and retries are not used, because the service calls no other
service at request time; callers can retry safely, since the endpoint is a read-only lookup. There is no queue,
outbox or database for the same reason: the data is immutable files built offline, so any pod gives the same answer
and a lost pod loses nothing. These would matter if the catalogue changed continuously.

</details>

<details>
<summary><b>Observability and load testing</b></summary>

<br />

The measured results (scoring optimisation, container, load tests and the Kubernetes run) are in
[`docs/performance.md`](docs/performance.md).

`/metrics` exposes request latency by route and status, requests in flight, search time, result cache hits and
misses, products loaded, index load time, and process CPU and memory. The pod template carries Prometheus scrape
annotations, and `observability/k8s/servicemonitor.yaml` is a ServiceMonitor for clusters that run the Prometheus
operator.

```bash
docker compose up --build
```

starts the service on port 8000, Prometheus on 9090 (with four alert rules: service down, 5xx rate, slow searches,
saturated pods) and Grafana on 3001 with a provisioned dashboard.

```bash
bash loadtest/run.sh 16 30s
```

drives the endpoint with k6 from its own container and prints the client's latency next to the service's own latency
from `/metrics`. The server-side figure leaves out time a request waited before the service started on it, so compare
the two.

</details>

---

### §07 · configuration

Every setting can be overridden with an environment variable prefixed `SIM_` ([`src/similarity/config.py`](src/similarity/config.py), [`src/service/settings.py`](src/service/settings.py)). The main ones:

| Variable | Default | Meaning |
|---|---|---|
| `SIM_ARTIFACTS_DIR` | `artifacts` | Where the built files are |
| `SIM_USE_IMAGE_FEATURE` | `true` | Use CLIP photo vectors as a signal |
| `SIM_CANDIDATE_POOL_SIZE` | `200` | Products retrieved from the index per query |
| `SIM_MAX_SIMILAR_PRODUCTS` | `50` | Largest `num_similar` accepted |
| `SIM_IMPORTANCE_STRENGTH` | `0.5` | 0 is pure rarity, 1 trusts the learned importance fully |
| `SIM_FUSION_WEIGHT_TEXT` / `_IMAGE` / `_ATTRIBUTES` | `1.0` | Weight of each signal in rank fusion; 0 turns a signal off |
| `SIM_API_CACHE_SIZE` | `4096` | Cached results in the API |
| `SIM_LOG_LEVEL` | `INFO` | Failed requests log at warning, successful ones at debug |
| `UVICORN_LIMIT_CONCURRENCY` | `64` | Open connections per pod before it answers 503 |

---

### §08 · design decisions and trade-offs

| Decision | Why | What it costs |
|---|---|---|
| **Retrieve 200, then score**, instead of scoring every product | Scoring the whole catalogue for every request would be slow and wouldn't scale | Candidates come from text vectors, so a product similar only by its photo, with a very different name, can be missed. The pool widens to 800 when filters leave too few results; a second retrieval from the image vectors would close the gap |
| **Rank fusion** instead of a weighted sum of scores | Text cosines, image cosines and attribute scores sit on different scales, and rank fusion needs no tuning to combine them | It keeps the order but ignores by how much one product beats another |
| **Equal votes** by default | Weighted fusion was tested on held-out queries and the gains were within noise, so there is no extra number to justify | The weights are settings if behaviour data later supports changing them |
| **CLIP** instead of ResNet or EfficientNet | CLIP was trained to match images with descriptions, so its vectors group clothing by what it is and how it looks rather than by ImageNet's 1,000 object classes | A larger model (ViT-B/32) and slower embedding at build time; serving only reads stored vectors |
| **Learned attribute importance, trusted halfway** | Rarity alone over-rewards brand | The weights come from LLM labels, not shoppers, so they are shrunk halfway towards equal and every multiplier stays between 0.5× and 1.8× |
| **Gender/age is a filter, not a score** | A men's shirt is never a good answer for a women's kurta, however close the text | When the group is unknown on either side, the product is kept and other signals decide |
| **Near-duplicates collapse to one result** | Re-listings of the same product (same photo, or same brand and name) would otherwise fill the list | Colour variants have different photos and stay separate |
| **Artifacts baked into the Docker image** | Every replica starts with identical, versioned data and no external storage | New products mean rebuilding the artifacts and the image. At larger scale the vectors would live in a vector database and new products would be indexed as they arrive |
| **Evaluation labels come from an LLM** | There are no real "similar" labels in the data, and co-purchase mixes alternatives with items bought together | LLM labels are a stand-in for human raters, with the limits set out in [`docs/evaluation.md`](docs/evaluation.md) |

---

### §09 · repository

```
src/similarity/      the search library: cleaning, features, duplicates, embeddings, index, scoring, search
src/service/         the FastAPI service
scripts/             build the artifacts, analyse features, run sample queries, benchmark the index
models/              learned attribute importance used in serving
experiments/         LLM-judge labels and the experiments behind the scoring choices
docs/                features, duplicates, evaluation and performance write-ups
reports/             generated analysis, sample-query and ANN benchmark reports
tests/               pytest suite on a made-up catalogue: API, filters, duplicates, scoring
k8s/                 Kubernetes manifests
observability/       Prometheus config and alerts, Grafana dashboard, ServiceMonitor
loadtest/            k6 load test with server-side latency report
docker-compose.yml   the service with Prometheus and Grafana
```

---

### §10 · next steps

- **Real behaviour data:** clicks or "also viewed" to replace model-made labels, then an A/B test on click-through.
- **Harder labelled pools,** so small differences between methods become measurable.
- **Hybrid retrieval:** add BM25 keyword matching beside the vector index for exact terms such as style names.
- **A re-ranking model** over the top candidates once there are enough real labels.
- **Incremental updates:** embed and index new products as they arrive instead of rebuilding.
