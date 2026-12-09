# Duplicates

Two different problems, handled in two places.

| | What it is | Where | What happens |
|---|---|---|---|
| Exact duplicate | The same listing crawled twice (same ASIN) | `cleaning.py`, `keep_most_complete_row_per_asin` | Removed. 471 rows; the most complete copy is kept, then the latest crawl |
| Near-duplicate | Different listings of the same item: a re-listing or a copy by another seller | `duplicates.py`, `add_duplicate_groups` | Kept, and marked with a shared `duplicate_group` |

Near-duplicates are not removed because each is a real listing with its own ID, and the API must answer for any product. At query time search uses `duplicate_group` to stop a product returning its own duplicates and to show one result per group.

## The rule

Two products are the same listing when their prices are within 2% (`duplicate_price_tolerance`) and their colours do not conflict, and either:

1. they use the **same photo URL**, or
2. they have the **same brand key and the same name key**, and do not have two different photos (`duplicate_requires_same_photo`). Products without a brand are compared by name alone.

A missing price or colour does not block a match: unknown is not evidence of a difference.

Matches are joined into groups with union-find (`ProductGroups`): if A matches B and B matches C, all three share a group even if A and C were never compared directly.

## Result

280 products (0.9%) fall into 133 groups of two or more. Most groups are pairs; the largest has 5 ("Rupa Jon Men's White Half Sleeves Vest Pack of 5", listed five times at four prices). The rule is deliberately strict: it should only join listings a shopper would call the same item.

## Colour and size variants: a decision

592 products have the same brand and the same name apart from colour or size words, for example "Aara Women's Navy Blue Dresses" and "Aara Women's Maroon Dresses", both ₹599. They have different photos, so the rule does not group them.

They are left as separate products on purpose. The maroon dress is a genuinely similar product to the navy one, so it can appear as a similar result and competes on its score like any other candidate. The trade-off: for a design sold in many colours, several of the top results can be its own colour variants.

## Leads checked and rejected

| Lead | Finding |
|---|---|
| Product URL pointing to a different ASIN (62% of rows) | No two products share one, so it does not reveal variant families |
| Placeholder images reused across many products | None: the most reused image appears 6 times, all real re-listings |
| Identical "customers also bought" lists (172 groups) | The groups mix different products, so the list is a recommendation artifact, not a duplicate signal |
| Seller ID | Filled for 28% only |
