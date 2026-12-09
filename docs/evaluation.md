# Evaluation

How the search is measured, what the numbers are, and which design choices they decided.

## The problem

The dataset has no "these two products are similar" labels. The only behavioural signal, `other_items_customers_buy`, records what was bought together. That mixes substitutes (two kurtas) with complements (a kurta and leggings) and favours the same brand, so it measures "goes with" as much as "looks like". The goal here is alternatives a shopper would consider instead of the product, so a separate answer key was needed.

## How the labels were made

An LLM judge stands in for human raters.

- **Rubric** ([`judge_prompt.md`](../experiments/attribute_importance/judge_prompt.md)): "A shopper is looking at product A. Would product B be a reasonable alternative to show them?" 3 near substitute, 2 same item type and target group but clearly different, 1 related but not an alternative (including items worn with A), 0 unrelated or wrong target group. Similar means 2 or more.
- **Set:** 100 query products from 49 child categories, 15 candidates each, 1,500 pairs. Candidates come from four sources: 8 text neighbours, 3 from the same child category, 2 from the same browsenode, 2 from another category.
- **Blind:** judges see only product facts (name, brand, category, target group, colour, fabric, price, weight), never the candidate source or any score. Labels are matched by product ID, never by row order.
- **Sanity check:** candidates from another category were judged similar 2% of the time; same child category 89%.
- **Can an LLM be trusted here?** A 15-query pilot ([`llm_judge_pilot`](../experiments/llm_judge_pilot/README.md)) gave the same pairs to Claude, Gemini, GPT, Grok, Mistral and Perplexity. Judges from different vendors agreed with weighted kappa 0.90 to 0.95 (1 is perfect, 0 is chance), which suggests the rubric is not one model's taste. The 100-query labels used below all come from Claude judges, so that cross-vendor check covers the rubric, not these exact labels.

## The metrics

Each query's 15 candidates are ranked by the method under test, then compared with the labels. Candidates that serving would filter out (wrong gender/age group, or a duplicate of the query) go to the bottom, as in serving.

- **Precision@3:** of the first three results, the share judged similar. Top three judged similar, similar, not similar gives 2/3 = 0.67.
- **NDCG@5:** how close the order of the first five is to the best possible order, using the 0 to 3 grades. Each position counts less the lower it sits (divided by log2 of position + 1). If the top five have grades 3, 2, 3, 0, 2, that is worth 3 + 2/1.58 + 3/2 + 0 + 2/2.58 = 6.54. If the best five grades among the query's 15 candidates are 3, 3, 3, 2, 2, the best order is worth 8.03, so NDCG@5 = 6.54 / 8.03 = 0.81.

Both are averaged over the 100 queries.

## Results

From [`ranking_results.txt`](../experiments/attribute_importance/ranking_results.txt), real MiniLM and CLIP vectors:

| Method | Precision@3 | NDCG@5 |
|---|---|---|
| Random order, filter only | 0.771 | 0.780 |
| Text only | 0.883 | 0.894 |
| Image only | 0.890 | 0.874 |
| Attributes, rarity only | 0.890 | 0.912 |
| Attributes, as served | 0.911 | 0.923 |
| Fused, rarity only | 0.920 | 0.919 |
| **Fused, as served** | **0.933** | **0.929** |

The gender/age and duplicate filter removes 165 pairs, and none of them were judged similar.

- **The served fusion beats every single signal on both metrics.** Text, image and attributes each miss different things, and rank fusion lets them cover for each other.
- **Image is strong at the top** (precision@3 0.890) even though the judges never saw photos: clothing that looks alike is usually the same kind of item.
- **Attributes order the top five best** among single signals (NDCG@5 0.912): category, target group and fabric say exactly what the item is.
- **Why rarity × learned importance at strength 0.5.** Rarity alone gives the most points to brand, because brands are rare. On the labels, a brand match added nothing once the other attributes were known (learned importance 0). The labels come from a model, so they are trusted only halfway: every attribute's multiplier stays between 0.5× and 1.8× of pure rarity. See [`attribute_importance`](../experiments/attribute_importance/README.md).

## Decisions tested

From [`results.txt`](../experiments/ranking_choices/results.txt), produced by [`compare_ranking_choices.py`](../experiments/ranking_choices/compare_ranking_choices.py).

### Brand removed from the embedding text (adopted)

The text model used to read "name. brand. category". The brand pulled products together because they shared a brand, not because they were the same kind of item.

| Embedding text | Text only | Fused, rarity only | Fused, as served |
|---|---|---|---|
| Name, brand, category | 0.840 / 0.873 | 0.893 / 0.906 | 0.900 / 0.915 |
| **Name, category** | **0.883 / 0.894** | **0.920 / 0.919** | **0.933 / 0.929** |

Precision@3 / NDCG@5. Every method improved, including the one that uses no labels, and nothing was tuned on the labels to get there. On 100 random queries, queries whose top 10 were all one brand fell from 14 to 10 of 74 branded queries, while category agreement stayed at 0.965. Brand still counts where it should: in the name when the seller wrote it there, and as an attribute match.

### Weighted rank fusion (rejected)

Fusion gives text, image and attributes one vote each. Giving the attributes vote a weight w was tested for w from 1 to 10. The weight was chosen on four folds of queries and scored on the fifth, so no query helped pick its own weight.

| Attributes | Equal votes | Weight chosen on other queries |
|---|---|---|
| Rarity only | 0.920 / 0.919 | 0.930 / 0.922 |
| As served | 0.933 / 0.929 | 0.920 / 0.923 |

One version gains 0.010 precision@3, the other loses 0.013. Both are about three of the 300 top-three slots, within noise for 100 queries, and they point in opposite directions. Equal votes stay: no extra setting to justify, and no weight fitted to model-made labels.

### Candidate pool of 400 (rejected)

The judged pools are fixed at 15 candidates, so the labels cannot score this. On 100 random queries, a pool of 400 returned the same top 10 as a pool of 200 90% of the time, with the same brand and category figures. The pool stays at 200. When filters leave too few results, the search already widens the pool up to 800.

## Limits

- The labels come from one model family (Claude) reading text, not from shoppers, and the judges never saw photos.
- "As served" rows use attribute importance learned from these same labels, so they are in-sample. The "rarity only" rows use no labels and are the fair comparison.
- Each query ranks only its 15 judged candidates, not the whole catalogue. Retrieval from 29,529 products is checked separately in [`sample_queries.md`](../reports/sample_queries.md).
- The pools are easy: random order already reaches 0.771 precision@3.
- 100 queries: differences under about 0.02 should be read as ties.

## Next steps

- Real behaviour data ("also viewed" or clicks) to replace model-made labels, then an A/B test on click-through.
- More labelled queries with harder pools (fewer obvious matches), so small differences become measurable.
