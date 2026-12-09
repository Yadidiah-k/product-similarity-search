# Attribute importance

The attribute score gives each matching attribute points equal to how rare the value is (`-log(share of products)`). Rarity says how surprising a match is, not how much it matters to a shopper: brands are rare, so a brand match earned the most points, even though two items from one brand are often different things.

This experiment learns how much each attribute matters, from labelled pairs, and blends that with rarity.

## Labels

100 query products from 49 child categories, 15 candidates each, 1,500 pairs. Candidates per query: 8 text neighbours (ranks 1 to 50), 3 from the same child category, 2 from the same browsenode, 2 from another category. No query from the pilot (`experiments/llm_judge_pilot`) is reused.

Ten Claude judges each scored 10 queries with the pilot rubric ([`judge_prompt.md`](judge_prompt.md)): 3 near substitute, 2 same item type and target group but clearly different, 1 related but not an alternative, 0 unrelated or wrong target group. Similar means 2 or more. Judges saw only product facts and never the candidate source. Labels are matched by product ID.

| Candidate source | Pairs | Judged similar |
|---|---|---|
| Other category | 202 | 2% |
| Same child category | 300 | 89% |
| Same browsenode | 198 | 90% |
| Text neighbour | 800 | 73% |

Files: `data/tasks_part_*.jsonl` (what each judge saw), `data/candidate_sources.csv`, `labels/judgements_part_*.jsonl`.

## Method

For every pair, `scoring.rarity_points` gives the rarity points earned and possible per attribute, exactly as serving computes them. A logistic regression on the points earned (plus an "unknown" flag per attribute) learns how much a point of each attribute raises the chance of "similar". Negative coefficients are set to 0, and the values are scaled to average 1. That is the learned importance.

The labels come from a model, not from shoppers, so they are not fully trusted. Serving uses a shrunk multiplier:

`multiplier = (1 - strength) + strength × learned importance`, with `strength = 0.5` (`SIM_IMPORTANCE_STRENGTH`)

Strength 0 is pure rarity and 1 trusts the labels fully. 0.5 was fixed before looking at the results, so no attribute can move far: the range is 0.5× to 1.8×. Points for a match are rarity × multiplier.

## Results

Held-out queries, 5 folds split by query, so no query is in both training and test. See [`results.txt`](results.txt).

| Strength | Pair AUC | Precision@3 | NDCG@5 |
|---|---|---|---|
| 0 (rarity only) | 0.882 | 0.887 | 0.910 |
| **0.5 (used)** | **0.916** | **0.908** | **0.920** |
| 1 (labels fully trusted) | 0.897 | 0.912 | 0.923 |

| Attribute | Learned | Multiplier at 0.5 |
|---|---|---|
| gender_age | 2.53 | 1.76 |
| fabric | 1.53 | 1.26 |
| color_family | 1.36 | 1.18 |
| browsenode | 1.32 | 1.16 |
| weight_g | 1.09 | 1.04 |
| child_category | 0.80 | 0.90 |
| price | 0.38 | 0.69 |
| brand_match_key | 0.00 | 0.50 |
| color | 0.00 | 0.50 |

A plain logistic regression without rarity scored higher on these labels (precision@3 0.939). Rarity was kept on purpose, so the score does not rest only on model-made labels.

## Limits

- Labels come from one model family. The pools are easy (69% of pairs judged similar), and the gain comes from a minority of queries.
- Only the attribute signal is evaluated here, not the full fused ranking with text and image.
- Candidate text neighbours came from development vectors, not the final MiniLM vectors.

## Reproduce

```bash
pip install scikit-learn
python experiments/attribute_importance/train_attribute_importance.py
```

Needs `artifacts/products.parquet` from `scripts/build_artifacts.py`. Writes `models/attribute_importance.json`.
