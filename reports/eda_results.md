# EDA results: key facts

Source: `reports/eda_report.md` (full tables), produced by `python scripts/run_eda.py`.
Dataset: Amazon.in Fashion, crawled 6-7 Feb 2020. 30,000 rows, 33 columns.
Every number below is a count or summary of the raw file.

## Corrections to earlier assumptions

| Earlier assumption | Measured fact |
|---|---|
| 22 fields | 33 columns |
| No colour field | `colour` column exists: 6,029 rows (20.1%). It lists the colour options of a listing (median 3, max 80), not the colour of the item |
| Weight placeholders include 4,540 g | 0 rows at 4,540 g. Largest real weight is 998 g |
| `meta_keywords` copies the name | Equal to the name in 1,915 rows; starts with the name in 27,810 rows (name plus brand/manufacturer) |
| 471 duplicate ASINs | 451 ASINs repeat, across 922 rows; removing extras drops 471 rows, leaving 29,529 |

## Identity and duplicates
- 30,000 unique `uniq_id`, 29,529 unique `asin`. Largest group for one ASIN: 3 rows.
- Copies of one ASIN always differ in `product_url`; they differ in `sales_price` in 48 groups and in `rating` in 2 groups.
- `asin` equals the ASIN in `product_url` for 37.8% of rows and the ASIN in `product_details` for 86.9% of rows that have one.

## Names
- 22,424 unique names; 2,571 names used by more than one row, covering 10,147 rows.
- Median name length: 50 characters, 8 words. 464 names contain non-ASCII characters.

## Brand
- Present: 21,857 rows (72.9%). Value "generic": 245. Informative brand: 21,608 rows (72.0%), 6,336 distinct brands.
- 3,497 brands (55.2%) appear on exactly one row. The 100 largest brands cover 25.7% of branded rows.
- Removing spaces and punctuation merges 42 spellings (6,336 to 6,294).

## Price
- Present and positive: 27,110 rows (90.4%). Range ₹39-₹9,988, median ₹590, mean ₹862.
- Skewness: 3.77 on price, 0.755 on log(price). 22 rows at or below ₹100, 303 at or above ₹5,000.
- `discount_percentage` present in 14,624 rows (48.7%).

## Weight
- Placeholder `999999999`: 23,745 rows (79.2%). Real-looking: 6,255 rows (20.8%).
- Units: g 6,113, grams 121, kilograms 11, kg 9, one free-text value.
- Exactly 4.54 g: 59 rows. Exactly 9.07 g: 63 rows. Below 20 g: 200 rows. Above 3,000 g: 0 rows.
- `Item_Weight` in `product_details`: 3,821 rows, all of which already have a real weight in `weight`.

## Ratings and reviews
- `rating`: numeric in all 30,000 rows; mean 4.04, median 4.0, 7,450 rows at 5.0.
- Parsed review count is 0 in 7,795 rows; all of them have a rating.
- With review count 1 (8,065 rows): review-text stars are whole numbers in 100%; the `rating` field is non-whole in 16%.
- `rating` differs from the review-text stars in 41.1% of reviewed rows.

| Review count | Products | Rating differs from text (%) | Mean abs. difference |
|---|---|---|---|
| 1 | 8,065 | 18.3 | 0.174 |
| 2 | 3,353 | 33.4 | 0.192 |
| 3-5 | 4,416 | 49.7 | 0.195 |
| 6-10 | 2,524 | 63.8 | 0.176 |
| 11-50 | 2,949 | 72.7 | 0.144 |
| 51+ | 898 | 66.0 | 0.093 |

- `no__of_reviews` has 3,452 values; it overlaps the parsed review count in 66 rows and equals it in 5.

## Categories
- `browsenode`: 29,480 rows (98.3%), 302 distinct, 66 appear once; the 10 largest cover 53.6%.
- Child category: 24,851 rows (82.8%), 218 distinct. Parent category: 25,497 rows, 19 distinct, 24,893 of them "ClothingAccessories".
- 146 browsenodes map to more than one child category; 121 child categories map to more than one browsenode.
- 5,050 rows have a browsenode but no child category; 421 the reverse; 99 have neither.

## Colour
- Name word list finds a colour in 8,598 rows (28.7%); `colour` column has one in 6,029 (20.1%); either: 13,935 (46.4%).
- Both present in 692 rows; in 341 of those the name colour is one of the listed options.

## Gender, age and fabric words
- A gender/age word appears in the name or child category for 28,063 rows (93.5%); in neither: 1,937.
- 2,377 names match two or more gender/age groups; 397 contain both a women's and a men's word.
- A fabric word appears in 12,313 names (41.0%); 962 contain two or more. Top: cotton 7,065, silk 1,466, rayon 984.

## Images
- 29,998 rows have a medium image URL (median 4 images, max 13); 28,841 have a large one. All on one host.

## Co-purchase text (`other_items_customers_buy`)
- 24,363 rows (81.2%), median 9 titles per row, 221,893 titles in total; 100,058 (45.1%) exactly equal a product name in the dataset.

## Other fields
- Prime = Y: 13,500 rows. Best-seller tag = Y: 13. Fulfilled by Amazon: 3,618.
- Seller name present: 8,364 rows (2,333 sellers). `left_in_stock` 3,057, `no__of_offers` 1,020, `technical_details` 1,154.
- Book-only fields: `formats___editions` 2 rows, `name_of_author_for_books` 1 row.
- Date first available: 28,814 rows, 2004-07-19 to 2020-02-06, median 2018-08-23.

## Relationships
- Spearman rank correlations between price, rating, review count and weight are all between -0.27 and 0.27.
- Median price by category: Women's Kurtas ₹649, Men's T-Shirts ₹396, Women's Sarees ₹599, Men's Formal Shirts ₹854, Boys' T-Shirts ₹299.
