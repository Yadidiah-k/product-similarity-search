# LLM-as-judge pilot

A small experiment to answer two questions:

1. Can AI models give consistent similarity labels for product pairs, so there is something closer to "similar" to evaluate against than co-purchase data?
2. Against those labels, how do different ways of scoring the structured (non-embedding) features compare: hand-set weights, learned weights, and label-free methods?

## Why

The dataset has no similarity labels. `other_items_customers_buy` is the only independent signal, but it records what is bought together, which mixes substitutes (two kurtas) with complements (a kurta and leggings) and favours the same brand. Learned weights follow whatever the labels reward, so co-purchase labels would teach "bought together", not "similar".

## Setup

**Judging set** (`build_judging_set.py`, seeded, reproducible): 15 query products from 15 different child categories, each with 10 candidates, 150 pairs. Candidates are drawn so the set covers clearly similar to clearly unrelated:

| Source | Pairs |
|---|---|
| Same child category, random | 60 |
| Same browsenode, random | 26 |
| Most shared name words | 15 |
| Same brand | 5 |
| Different category, random (sanity check) | 44 |

Judges see only product facts (name, brand, maker, category, target group, colour, fabric, price, weight), in shuffled order, with no scores and no hint of the source. Photos are not included.

**Rubric** ([`judge_prompt.md`](judge_prompt.md)): "A shopper is looking at product A. Would product B be a reasonable alternative to show them?" Scores 0 to 3: 3 near substitute, 2 same item type and target group but clearly different, 1 related but not an alternative (including items worn with A), 0 unrelated or wrong target group. Similar means a score of 2 or more.

**Judges:** two independent Claude sub-agents with the same rubric, then Gemini, GPT, Grok, Mistral and Perplexity, each given `judge_prompt.md` in a fresh chat.

## Results

### The judges agree across model families

| | Claude A | Claude B | Gemini | GPT | Grok | Mistral | Perplexity |
|---|---|---|---|---|---|---|---|
| Mean score | 1.61 | 1.63 | 1.61 | 1.55 | 1.79 | 1.60 | 1.51 |
| Agreement with the 7-judge consensus on similar yes/no | 98% | 97% | 99% | 97% | 99% | 98% | 99% |

Weighted kappa between judges from different vendors is 0.90 to 0.95 (1 is perfect agreement, 0 is chance). The two Claude judges agree at 0.99, which says less because they are the same model. Candidates from other categories average 0.14 out of 3 in the consensus, as they should.

Only 5 of 150 pairs differ by 2 or more points. Three are genuinely ambiguous: a Nehru jacket against listings that only say "Men's Jacket" (twice), and a printed vest against a tummy-tucker shaping vest. The other two are GPT mistakes of different kinds. In the belt query, GPT's reason describes a men's leather belt while the candidate is a printed T-shirt, so its answer slipped to the wrong row. In the babydoll query, GPT scored an exact duplicate listing 1 because the listing's category field says camisole: it read the right row and judged it wrongly from a mislabelled category.

### GPT's answers slipped by a row

In the girls' T-shirt and men's vest queries, GPT's scores line up with the other judges almost exactly once moved by one row (mean gap 1.60 and 1.25 as given, 0.22 and 0.06 shifted), and its reasons describe the neighbouring product. GPT is excluded for those 20 pairs. The belt row above is one more slip outside those queries, so labels must always be matched by product ID, never by row order.

### Scorers against each judge

Structured features only, after the gender/age filter, so the comparison is about scoring. Each cell is precision@3 / NDCG@5 (NDCG@5 rewards putting the most similar items first; 1 is perfect).

| Method | Consensus | Claude | Gemini | Grok | Mistral | Perplexity |
|---|---|---|---|---|---|---|
| Random | 0.87 / 0.79 | 0.82 / 0.76 | 0.87 / 0.79 | 0.87 / 0.81 | 0.84 / 0.79 | 0.87 / 0.78 |
| Hand-set rules | 0.91 / 0.89 | 0.89 / 0.87 | 0.93 / 0.90 | 0.93 / 0.91 | 0.91 / 0.90 | 0.89 / 0.86 |
| Logistic regression (leave one query out) | 0.91 / 0.83 | 0.91 / 0.82 | 0.93 / 0.81 | 0.93 / 0.88 | 0.87 / 0.82 | 0.96 / 0.87 |
| Rarity weighting (no labels) | 0.91 / 0.89 | 0.87 / 0.87 | 0.93 / 0.91 | 0.93 / 0.92 | 0.91 / 0.89 | 0.91 / 0.88 |
| Rank fusion (no labels) | 0.91 / 0.90 | 0.87 / 0.87 | 0.96 / 0.92 | 0.96 / 0.94 | 0.91 / 0.89 | 0.89 / 0.89 |

- **Rarity weighting:** a match on a value counts by how rare it is, `-log(share of products with that value)`. Sharing "cotton" (52% of products) is worth 0.6; sharing "linen" is worth 4.6.
- **Rank fusion:** each feature ranks the candidates separately and the ranks are combined as `sum of 1 / (60 + rank)`. No weights and no score scales to align.
- **Logistic regression** learns one weight per feature from the labels. With 15 queries it overfits: on the Claude labels it learned that a larger price gap makes products more similar.

## What this shows, and what it does not

- Five model families give nearly the same similarity judgements, so the labels are not one model's taste. They still read text only, and they are all language models.
- With no hand-set weights, rarity weighting and rank fusion match or beat the hand-set rules on NDCG@5 for 5 of 6 label sets, and rank fusion has the best or tied-best NDCG@5 on 5 of 6. Logistic regression has the lowest NDCG@5 of the non-random methods on 5 of 6.
- Structured features rule things out well (wrong target group, wrong category) but cannot tell item types apart within a category: a boys' waistcoat set scores like a kurta-pyjama set. Text has to do that. Candidates with the most shared name words were the most similar of any source (2.70 of 3).
- This is a pilot. 15 queries and fairly easy pools (77% of candidates are similar after the gender filter, so random already scores 0.82 to 0.87) cannot separate the methods with confidence. A larger set with harder pools is needed.

## Files

| File | What it is |
|---|---|
| `judge_prompt.md` | The full prompt with all 150 pairs, as given to the external models |
| `data/tasks.jsonl` | The 15 queries and their candidates |
| `data/candidate_sources.csv` | Which source each candidate came from (never shown to judges) |
| `labels/claude_judge_a.jsonl`, `labels/claude_judge_b.jsonl` | The two Claude judges: score, similar, reason per pair |
| `labels/external_models.csv` | Scores and reasons from Gemini, GPT, Grok, Mistral and Perplexity |
| `build_judging_set.py` | Rebuilds `data/` from the dataset (seeded) |
| `compare_scorers.py` | The five scoring methods against the Claude labels |
| `analyze_judges.py` | Agreement across all judges and the scorer comparison per judge |
| `results_claude_judges.txt`, `results_all_judges.txt` | Output of the two scripts |

Run from the repository root after placing the dataset in `data/`:

```
python experiments/llm_judge_pilot/compare_scorers.py
python experiments/llm_judge_pilot/analyze_judges.py
```

They need `scikit-learn`, `scipy` and `lightgbm` in addition to `requirements.txt`.
