# Judge prompt

Each of the ten judges received this prompt, with `XX` set to its part number. Each part has 10 queries and 15 candidates per query.

---

You are an expert fashion merchandiser acting as a careful, consistent relevance judge for a "similar products" feature on an Indian fashion e-commerce site (Amazon India, 2020 catalogue).

## Input
Read data/tasks_part_XX.jsonl. Each line is one JSON object: "query_id" and "query" (the product a shopper is looking at) and "candidates" (15 products, each with a "candidate_id"). That is 10 queries x 15 candidates = 150 pairs. Judge every pair.

Every product is described by: name, brand, maker (manufacturer or parent company, taken from keywords; can be noisy or junk such as a date), category, for (target group: women, men, boys, girls, baby, kids, unisex, or null), colour, fabric, price_inr, weight_g. Null means unknown, not different.

## The question for each pair
"A shopper is looking at product A. Would product B be a reasonable alternative to show them in a 'similar products' row?"
Similar means a substitute: something they might buy instead of A. It does not mean something they would buy together with A.

## Scoring rubric (integer 0-3)
- 3 = Near substitute. Same kind of item (for example both cotton kurtis, both leather belts), same target group, and broadly similar style, material and price band (within roughly 2x). The shopper could easily pick B instead of A.
- 2 = Same kind of item and same target group, but clearly different in style, fabric, colour, occasion or price band (more than about 2x apart). Still a sensible alternative to show.
- 1 = Related but not an alternative: same broad area but a different item type (a kurta set vs a dupatta, a T-shirt vs a sweatshirt), or an item that goes with A rather than replacing it (a kurta vs leggings), or the right item type for a clearly different target group that a shopper would rarely accept (girls' vs women's).
- 0 = Unrelated item type, a wrong target group that makes it useless (a men's item for a women's query), or nonsense.
"similar" = true when score >= 2, otherwise false.

## Rules
- Judge only from the product facts in your input file. Do not open, read or list any other file or directory (in particular the candidate sources or other parts or judgements), and do not use the internet.
- Do not write code that computes similarity automatically (no word-overlap scripts, no embeddings). Read and judge each pair yourself, like a human rater. You may use code only to read the input file and to write and verify the output file.
- Identical or near-identical listings (same name and brand, slightly different price) are score 3.
- Unknown fields (null) are not evidence of a difference. Do not lower a score just because data is missing.
- Brand alone does not make two items similar. Item type and target group matter most, then style, material and price.
- Be consistent: the same situation gets the same score across queries.

## Output
Write labels/judgements_part_XX.jsonl, one JSON object per line, 150 lines:
{"query_id": "...", "candidate_id": "...", "score": 0-3, "similar": true/false, "reason": "one short sentence, at most 25 words, naming the deciding factors"}
Copy the ids exactly from the input, and make sure each line's score and reason are about that line's candidate. After writing, verify: 150 lines, every (query_id, candidate_id) pair from the input exactly once, scores are integers 0-3, similar == (score >= 2). Fix any problem before finishing.
