# Feature analysis

29,529 products. Co-purchase pairs come from `other_items_customers_buy`: a listed title counts when it matches exactly one product name. That gives 19,559 pairs over 12,225 query products. Pairs of near-identical names are excluded.

Lift compares how often a feature matches in co-purchased pairs with how often it matches in random pairs. Lift within category repeats that against random pairs from the same child category, so it shows what a feature adds once the product type is already the same.

## Coverage

| feature | products with a value | distinct values | most common value share | used as |
|---|---|---|---|---|
| browsenode | 99.7% | 302 | 12.0% | category score (same browsenode = 1.0) |
| child category | 82.6% | 218 | 13.7% | category score (same child category = 0.7) |
| brand | 72.2% | 6,294 | 2.3% | brand score, weight 0.10 |
| colour | 28.9% | 42 | 20.3% | colour score, weight 0.10 |
| colour family | 28.9% | 15 | 20.3% | colour score partial credit (0.5) |
| fabric | 43.5% | 29 | 52.3% | fabric score, weight 0.05 |
| gender/age | 87.9% | 7 | 43.8% | hard filter before scoring |
| price | 90.2% |  |  | price score exp(-|log gap|/0.5), weight 0.15 |
| weight | 20.5% |  |  | weight score, only when both known, weight 0.05 |

## Signal against co-purchase

Random pairs: 97,788. Same-category random pairs: 91,327. Price and weight count as matching when within 25% of each other.

| feature matches | co-purchase pairs with both values | co-purchased | random pair | lift vs random | random pair, same child category | lift within category |
|---|---|---|---|---|---|---|
| browsenode | 19450 | 80.9% | 4.8% | 16.7x | 91.2% | 0.89x |
| child category | 18044 | 83.5% | 5.7% | 14.6x | 100.0% | 0.83x |
| brand | 13691 | 44.2% | 0.1% | 306.3x | 2.3% | 18.89x |
| colour | 2492 | 29.6% | 8.3% | 3.6x | 12.1% | 2.46x |
| colour family | 2492 | 32.9% | 11.1% | 3.0x | 15.5% | 2.12x |
| fabric | 8575 | 71.9% | 29.5% | 2.4x | 39.8% | 1.81x |
| gender/age | 17483 | 98.2% | 36.4% | 2.7x | 99.7% | 0.99x |
| price within 25% | 18915 | 53.3% | 19.4% | 2.8x | 30.5% | 1.75x |
| weight within 25% | 1949 | 72.0% | 25.1% | 2.9x | 36.6% | 1.97x |

## Fields not used

| field not used | why |
|---|---|
| parent category | filled for 85%; one value ('ClothingAccessories') covers 98% of those |
| best seller tag | 13 products marked Y |
| colour column | filled for 20%; 100% of those list several colour options, not the item's colour |
| meta keywords | start with the product name for 94% of products |
| raw weight | 79% hold the placeholder 999999999; real weight left for 20% |
| discount percentage | filled for 49%; describes a promotion, not the product |
| seller name | filled for 28%; describes who sells, not what is sold |
| Amazon Prime flag | 'N' for 55%; a delivery option |
