# Pipeline report


## Steps run

| step | rows_before | rows_after | columns_after | seconds |
|---|---|---|---|---|
| drop_exact_duplicates | 30,000 | 29,529 | 33 | 0.36 |
| clean_fields | 29,529 | 29,529 | 16 | 1.02 |
| add_text_columns | 29,529 | 29,529 | 21 | 5.11 |
| add_categorical_features | 29,529 | 29,529 | 24 | 0.86 |
| fill_browsenode | 29,529 | 29,529 | 26 | 0.28 |
| group_near_duplicates | 29,529 | 29,529 | 27 | 0.24 |


## Near-duplicate grouping

| metric | value |
|---|---|
| rows | 29,529 |
| distinct products after near-duplicate grouping | 29,382 |
| near-duplicate groups with 2+ rows | 133 |
| rows inside those groups | 280 |
| largest group | 5 |


## Feature coverage in the final table

| feature | present | present_% | missing |
|---|---|---|---|
| name | 29,529 | 100 | 0 |
| name_key | 29,529 | 100 | 0 |
| brand | 21,312 | 72.2 | 8,217 |
| brand_key | 21,312 | 72.2 | 8,217 |
| color | 8,529 | 28.9 | 21,000 |
| color_family | 8,529 | 28.9 | 21,000 |
| price | 26,640 | 90.2 | 2,889 |
| weight_g | 6,047 | 20.5 | 23,482 |
| child_category | 24,399 | 82.6 | 5,130 |
| browsenode | 29,020 | 98.3 | 509 |
| browsenode_filled | 29,432 | 99.7 | 97 |
| gender_age | 25,949 | 87.9 | 3,580 |
| fabric | 12,852 | 43.5 | 16,677 |
| image_url | 29,527 | 100 | 2 |
| name_clean | 29,529 | 100 | 0 |
| text_clean | 29,529 | 100 | 0 |
| size_tokens | 3,444 | 11.7 | 26,085 |
| model_codes | 2,401 | 8.1 | 27,128 |
| pack_count | 1,974 | 6.7 | 27,555 |
| review_count > 0 | 21,775 | 73.7 | 7,754 |


## Integrity checks (every violation count should be 0)

| check | violations |
|---|---|
| name_clean missing or empty | 0 |
| name_clean or text_clean with non-ASCII characters | 0 |
| name_clean shorter than 2 words | 11 |
| duplicate ASINs left | 0 |
| duplicate product_id left | 0 |
| empty names | 0 |
| name_key missing | 0 |
| price not positive | 0 |
| weight_g equal to a known placeholder | 0 |
| weight_g outside allowed range | 0 |
| rating outside 1-5 | 0 |
| rating_adjusted outside 1-5 | 0 |
| rating_adjusted missing | 0 |
| brand present but brand_key missing | 0 |
| color present but color_family missing | 0 |
| negative review_count | 0 |
| browsenode_filled differs from original browsenode where original exists | 0 |


## Rating adjustment

| metric | value |
|---|---|
| reviewed products | 21,775 |
| products with a rating and 0 reviews | 7,754 |
| neutral rating (mean of reviewed products) | 4.043 |
| 0-review products whose adjusted rating equals the neutral rating | 7,754 |
| mean adjusted rating, 1 review and rating 5.0 | 4.13 |
