# Text embedding variants and CLIP image signal

Evaluation: co-purchase labels (query -> "customers also bought"), one fixed random subset of 4,000 queries (seed 0), identical across variants. Pools are the text top-200 after the gender/age filter. Pool features are computed on the pool only (the earlier harness scored the whole catalog), so category shrinkage uses the pool mean as prior. This is identical across variants, so comparisons are paired, but absolute numbers differ slightly from the earlier 5-seed harness. Differences are paired over queries with a 95% bootstrap interval (2,000 resamples); an interval containing 0 is labelled noise.

## Task A: embedding variants

| Variant | Model / column | Vector length | File size | Seconds |
|---|---|---|---|---|
| 1 | all-MiniLM-L6-v2 / text | 384 | 45.4 MB | 296.6 |
| 2 | all-MiniLM-L6-v2 / text_clean | 384 | 45.4 MB | 314.8 |
| 3 | bge-small-en-v1.5 / text | 384 | 45.4 MB | 363.6 |
| 4 | all-mpnet-base-v2 / text | 768 | 90.7 MB | 1186.3 |

Timings are on a shared CPU, and variants 1 and 2 ran concurrently with each other, so they are inflated and only roughly comparable. Variant 1 was recomputed (not the shared text_embeddings.npy, which was being rewritten).

Retrieval recall@200:

| Variant | before filter | after filter |
|---|---|---|
| 1 minilm text | 0.6928 | 0.6884 |
| 2 minilm text_clean | 0.6919 | 0.6876 |
| 3 bge-small text | 0.7132 | 0.7082 |
| 4 mpnet text | 0.6770 | 0.6720 |

Ranking (LightGBM rows are the held-out half of the 4,000 queries, single split: train 2,000 / test 2,000):

| Variant | Strategy | recall@10 | hit@10 | MRR |
|---|---|---|---|---|
| 1 | text only | 0.3484 | 0.4405 | 0.2507 |
| 1 | pool mean | 0.3500 | 0.4457 | 0.2470 |
| 1 | LightGBM | 0.3795 | 0.4720 | 0.2811 |
| 2 | text only | 0.3424 | 0.4348 | 0.2508 |
| 2 | pool mean | 0.3485 | 0.4425 | 0.2458 |
| 2 | LightGBM | 0.3709 | 0.4645 | 0.2736 |
| 3 | text only | 0.3590 | 0.4515 | 0.2576 |
| 3 | pool mean | 0.3341 | 0.4255 | 0.2387 |
| 3 | LightGBM | 0.3957 | 0.4920 | 0.2987 |
| 4 | text only | 0.3428 | 0.4340 | 0.2483 |
| 4 | pool mean | 0.3441 | 0.4343 | 0.2433 |
| 4 | LightGBM | 0.3735 | 0.4675 | 0.2835 |

Paired differences against variant 1 (mean [95% CI]; LightGBM over the 2,000 test queries, others over 4,000):

| Variant | Metric | recall@10 | hit@10 | MRR |
|---|---|---|---|---|
| 2 | retrieval@200 before filter | -0.0009 [-0.0041, +0.0025] noise | | |
| 2 | retrieval@200 after filter | -0.0008 [-0.0040, +0.0026] noise | | |
| 2 | text only | -0.0059 [-0.0097, -0.0021] real | -0.0057 [-0.0103, -0.0010] real | +0.0002 [-0.0029, +0.0034] noise |
| 2 | pool mean | -0.0015 [-0.0044, +0.0013] noise | -0.0032 [-0.0065, +0.0000] noise | -0.0013 [-0.0034, +0.0008] noise |
| 2 | LightGBM | -0.0086 [-0.0180, +0.0011] noise | -0.0075 [-0.0185, +0.0045] noise | -0.0075 [-0.0155, +0.0006] noise |
| 3 | retrieval@200 before filter | +0.0204 [+0.0117, +0.0288] real | | |
| 3 | retrieval@200 after filter | +0.0198 [+0.0110, +0.0282] real | | |
| 3 | text only | +0.0106 [+0.0026, +0.0177] real | +0.0110 [+0.0020, +0.0195] real | +0.0069 [+0.0017, +0.0123] real |
| 3 | pool mean | -0.0160 [-0.0223, -0.0096] real | -0.0203 [-0.0278, -0.0127] real | -0.0083 [-0.0121, -0.0047] real |
| 3 | LightGBM | +0.0162 [+0.0048, +0.0271] real | +0.0200 [+0.0070, +0.0335] real | +0.0177 [+0.0083, +0.0272] real |
| 4 | retrieval@200 before filter | -0.0158 [-0.0246, -0.0073] real | | |
| 4 | retrieval@200 after filter | -0.0164 [-0.0253, -0.0080] real | | |
| 4 | text only | -0.0055 [-0.0143, +0.0018] noise | -0.0065 [-0.0168, +0.0023] noise | -0.0023 [-0.0074, +0.0027] noise |
| 4 | pool mean | -0.0059 [-0.0123, +0.0009] noise | -0.0115 [-0.0192, -0.0035] real | -0.0037 [-0.0077, +0.0001] noise |
| 4 | LightGBM | -0.0060 [-0.0179, +0.0056] noise | -0.0045 [-0.0185, +0.0095] noise | +0.0025 [-0.0073, +0.0121] noise |

Reading:
- bge-small is the only variant that beats MiniLM, by about +0.01 recall@10 for text-only, +0.016 with LightGBM, and +0.02 retrieval recall@200. All real at 95%, but small (1 to 2 points). bge-small is the same size and similar cost as MiniLM. Its pool-mean score is worse (-0.016, real): bge cosines are compressed into a narrow high range, so the text term has less spread against the other features under fixed weights. That suggests the fixed weights would need retuning for bge, and the learned ranker handles it.
- text_clean is not better. Text-only recall@10 is slightly worse (-0.006, real); other differences are noise. Cleaning size/code text does not help co-purchase retrieval (sizes and codes may even carry signal).
- mpnet is not better and is 4x slower to embed with twice the storage. Its retrieval recall@200 is worse (-0.016, real); ranking differences are noise.
- LightGBM interval widths are larger because only 2,000 test queries and a single train/test split; the sign agrees with the other strategies but treat the magnitudes as rough.

## Task B: CLIP image cosine as an extra signal

Setup: MiniLM text top-200 pools (variant 1), score = text_cosine + w * image_cosine; image cosine is 0 unless both products have a valid image embedding (3,994 of 4,000 queries have one). Text-only ranking, no other features.

| w | recall@10 | hit@10 | MRR | diff recall@10 vs w=0 | diff hit@10 | diff MRR |
|---|---|---|---|---|---|---|
| 0 | 0.3484 | 0.4405 | 0.2507 | baseline | baseline | baseline |
| 0.1 | 0.3548 | 0.4482 | 0.2573 | +0.0064 [+0.0032, +0.0097] real | +0.0077 [+0.0037, +0.0120] real | +0.0067 [+0.0038, +0.0093] real |
| 0.25 | 0.3599 | 0.4522 | 0.2618 | +0.0115 [+0.0067, +0.0164] real | +0.0118 [+0.0060, +0.0175] real | +0.0111 [+0.0074, +0.0150] real |
| 0.5 | 0.3693 | 0.4647 | 0.2688 | +0.0209 [+0.0146, +0.0277] real | +0.0243 [+0.0170, +0.0320] real | +0.0181 [+0.0130, +0.0230] real |
| 1.0 | 0.3781 | 0.4768 | 0.2749 | +0.0297 [+0.0218, +0.0382] real | +0.0362 [+0.0270, +0.0458] real | +0.0242 [+0.0177, +0.0303] real |

The gain grows monotonically and has not peaked at the edge of the grid (w=1.0), so a larger w may do better; the grid was not extended. Choosing the best w from this grid on these same queries is optimistic; it should be tuned on a separate split (and ideally with the full feature set) before use.

Union retrieval (text top-100 union image top-100, versus text top-200; mean union size 188.6; queries without an image fall back to text top-200):

| Candidate set | recall | diff vs text top-200 |
|---|---|---|
| text top-200 before filter | 0.6928 | |
| text top-200 after filter | 0.6884 | |
| union before filter | 0.7073 | +0.0145 [+0.0054, +0.0237] real |
| union after filter | 0.7024 | +0.0140 [+0.0049, +0.0231] real |

## Caveats
- The label is co-purchase ("also bought"), not similarity. It rewards complements and brand/style neighbours, and it plausibly favours signals that capture visual style (image) and may under-credit near-identical substitutes. Gains here do not necessarily mean better "similar product" results.
- Only 19,777 pairs; 4,000 sampled queries; bootstrap is over queries only (single embedding run per model, no model-seed variation).
- The image gain may partly reflect that co-purchased items share a look or catalog photo style; not separated here.
- Task B uses text-only ranking; the gain on top of the full feature set (price, brand, category) may be smaller.
- Several metrics and variants were compared with no multiplicity correction; the marginal intervals (text_clean text-only, mpnet hit@10 in pool mean) should be treated as weak.

## Reproduction
`PYTHONPATH="src;experiments" .venv/Scripts/python experiments/embed_model_variants.py` (embeddings and timings.jsonl in artifacts/experiments/), then `compare_embedding_models.py` (Task A) and `compare_image_signal.py` (Task B). Raw logs: artifacts/experiments/task_a.log, task_b.log.
