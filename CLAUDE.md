# Project context for Claude Code

## What this is
SAP take-home for a Machine Learning Engineer role (UAE).
Brief: https://github.com/punitmishra/sap-cxii-tech-ex-01
Received Fri 4 Dec 2026, 5 working days. Target submission Thu 10 Dec, hard stop Fri 11 Dec.
Reviewers want clear reasoning and well-structured code. The README's design
decisions and trade-offs matter as much as the code.

Deliverables:
1. `find_similar_products(product_id: str, num_similar: int) -> List[str]`
2. FastAPI `GET /find_similar_products?product_id=&num_similar=`, Dockerfile deployable on Kubernetes
3. Bonus: ANN vector search (cite the paper), optional multimodal (text + image)

## How to work with Yadidiah
- He is learning this end to end and wants production-grade work, not a toy.
- Explain every new term before using it. Be direct and honest; no sugarcoating.
- Workflow chosen: Claude writes and pushes each step with an explanation; he reviews and runs it.
- He must be able to defend every line in the interview, so keep code readable.
- Code style: write like a human. No code comments or docstring blocks, no committed tests (tests/ is gitignored), descriptive function names. Explain in chat, not in the code.

## Data (data/*.ldjson, 30,000 rows, 33 columns; git-ignored)
Full measured facts: `reports/eda_results.md` (summary) and `reports/eda_report.md` (all tables); regenerate with `python scripts/run_eda.py`.
Coverage after cleaning: rating/image ~100%, price 90%, browsenode 98%, child_category 83%,
brand 72% (excluding "Generic"), gender/age ~93% (name or category), fabric ~40%,
color 29% (extracted from name; a `colour` column exists for 20% but lists colour options, not the item's colour), real weight 21%.

Findings:
- 451 ASINs repeat across 922 rows (471 rows removed by deduping; 29,529 remain). Dedupe by ASIN, or a product returns itself.
- The `rating` field is NOT a plain average of written reviews. With 1 review it shows
  4.4 etc., and disagreement with the "X out of 5 stars N customer reviews" text grows
  with review count. Likely includes star-only ratings. Decision: use `rating`, treat
  parsed review_count as a lower bound, Bayesian-shrink toward the mean of reviewed products.
  7,795 products have a rating but 0 written reviews: probably real, not fake. Document this as an assumption.
- Weight: 79% sentinel 999999999. Exactly 4.54 g (59 rows) and 9.07 g (63 rows) equal 0.01/0.02 lb in grams; no 4540 g rows exist; max real weight 998 g; 200 rows below 20 g.
- Price ₹39–₹9,988, median ₹590. Seller-set, so stored values are never clipped or altered; log is used only inside the price-similarity function.
- Generic names repeat as different products ("BIBA Women's Straight Kurta" x70, different prices).
  Text similarity alone cannot separate them; price/color/image must.
- Brand: 6,336 brands, 55% singletons, spelling variants ("aruna fashions" vs "arunafashions").
- parent_category is useless (83% ClothingAccessories). best_seller_tag: only 13 "Y".

## Agreed design
- Offline build script -> artifacts/ ; API only loads artifacts and searches.
- Retrieve -> score -> re-rank:
  1. Hard filter: gender/age group when known.
  2. Retrieve ~200 candidates by text embedding (all-MiniLM-L6-v2, L2-normalised, cosine).
     Text = name + brand + category (+ maybe other_items_customers_buy).
  3. Score candidates: weighted sum (weights in config) of text sim, category hierarchy
     (same browsenode 1.0 / same child 0.7 / else 0), brand exact match (normalised),
     color match (same family 0.5), fabric match, price sim exp(-|Δlog price|/tau).
     weight sim exp(-|Δlog weight|/tau) only when both products have a real weight (20.8% of rows).
     Missing feature -> drop it and renormalise weights.
  4. Re-rank: final = sim + 0.05 * (quality - mean). Unrated products get a neutral bonus of 0,
     never excluded (avoids cold-start bias). Rating is NOT part of similarity.
  5. Collapse near-duplicate groups so results show one per group.
- No one-hot vectors (we score candidates directly). No neural embeddings for categoricals (no labels).
- Search: exact brute-force baseline + HNSW (Malkov & Yashunin 2018) via FAISS;
  report recall@10 and latency. Optionally FAISS IVF.
- Evaluation without labels: category agreement @10 and example queries in the README.

## Planned but not built yet (Step 1.5)
- `find_duplicates`: exact by ASIN; near-dup = block by brand, then name sim >= 0.95
  AND price within 2% AND same color if known; group via connected components. pHash if images are added.
- Anomaly detection, generic and per category: MAD robust z-score + Isolation Forest + LOF,
  flag on 2-of-3 vote. Evaluate with pseudo-labels (known weight placeholders) -> precision/recall/F1.
  Open question to Yadidiah: full ensemble or a lighter version to save time.
- Extract gender/age, fabric, browsenode in data.py; color families.

## Roadmap
- [x] Step 1: skeleton, config.py, data.py cleaning, 14 tests
- [x] Step 1.5: duplicates, extra features, modular normalisation pipeline (anomaly ensemble dropped by decision)
- [x] Step 2: features + embeddings -> scripts/build_text_embeddings.py, image pipeline -> artifacts/
- [x] Step 3: search.py (exact + HNSW), evaluation and ANN benchmark reports
- [x] Step 4: FastAPI src/similarity/api.py (Pydantic, 404/422/500/503, /health, /ready, LRU cache, timing logs); app.py at repo root matches the brief's `uvicorn app:app`
- [x] Step 5a: Dockerfile (multi-stage, slim, non-root, healthcheck, artifacts baked in), requirements-api.txt (no torch at serve time), k8s/ deployment + service + configmap with startup/readiness/liveness probes
- [x] Step 5c: observability + resilience: telemetry.py (OTel traces/metrics via OTLP, JSON logs with trace ids), search-step spans by wrapping (search.py untouched), load shedding 429 + Retry-After, timeouts 504, thread-safe LRU cache with hit/miss metrics; docker-compose with collector, Jaeger, Prometheus, Grafana dashboard
- [ ] Next (agreed): precompute top-K lookup; later the event-driven indexer (Redis Streams, embed_new_products with fit/transform split, versioned hot-swap, DLQ)
- [x] Step 5b: README (design, trade-offs, honest evaluation incl. circular metrics and co-purchase caveat, Part 3 with HNSW citation, AI-assistance note, how to run)
- [x] Frontend: src/similarity/static/index.html served at /, catalogue.py + /products/* endpoints (lookup, name search, sample)
- [ ] Run scripts/check_hnsw_pool_recall.py on the real MiniLM embeddings and commit reports/hnsw_pool_recall.md (FAISS does not raise efSearch to k; on stand-in vectors efSearch 64 gave recall@200 0.76, 256 gave 0.985)
- [ ] Before submitting: turn off use_label_reliability (no measurable effect), final numbers on the 12k co-purchase query set, test `docker build` + `docker run` locally

## Serving notes
- The API depends only on the `ProductSearcher` protocol (find_similar_products, explain_similar_products). Any change inside search.py is picked up without touching api.py, as long as those two methods keep their signatures.
- `create_app(load_searcher=...)` takes the searcher factory, so tests inject a fake and the server loads `SimilaritySearcher.from_artifacts`.
- Serving never runs a model: every product is already embedded offline. sentence-transformers is imported lazily so the API image ships without torch.
- Build order before `docker build`: run_pipeline.py -> build_text_embeddings.py -> image pipeline (optional) -> build_hnsw_index.py, so artifacts/ is complete.

## Observability notes
- Measured on real search path: request ~12 ms, of which score_candidates ~8 ms, retrieval ~1 ms. Scoring is the bottleneck.
- Exporters retry with backoff on their own; the API keeps serving if the collector is down.
- Dashboard metric names verified against the Prometheus naming translation; the compose stack itself was not run in Claude's workspace (Docker Hub blocked).

## Commands
pip install -r requirements.txt
pytest
