# Image pipeline report


## Steps run

| step | rows_before | rows_after | columns_after | seconds |
|---|---|---|---|---|
| drop_exact_duplicates | 30,000 | 29,529 | 33 | 0.28 |
| clean_fields | 29,529 | 29,529 | 16 | 0.68 |
| attach_image_features | 29,529 | 29,529 | 19 | 0.12 |
| add_text_columns | 29,529 | 29,529 | 24 | 3.28 |
| add_categorical_features | 29,529 | 29,529 | 27 | 0.58 |
| fill_browsenode | 29,529 | 29,529 | 29 | 0.2 |
| group_near_duplicates | 29,529 | 29,529 | 30 | 0.16 |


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

## Image status

| image_status | rows |
|---|---|
| ok | 29,390 |
| http_404 | 137 |
| no_image | 2 |


## Image feature coverage

| metric | value |
|---|---|
| rows | 29,529 |
| rows with a phash | 29,390 |
| rows with a valid embedding | 29,390 |


## Alignment check on 20 sampled rows (embedding row vs manifest row, norm)

| product_id | manifest_status | embedding_row | row_matches_manifest | norm | norm_ok |
|---|---|---|---|---|---|
| 2d7fb03e6ff54c2826b420246eb65c07 | ok | 13,055 | 1 | 1 | 1 |
| 8ee87dc40cf02c6ed48eb47c214c5f97 | ok | 3,738 | 1 | 1 | 1 |
| 919d5bb10bbdd3fedf334bc855bbc2ff | ok | 27,830 | 1 | 1 | 1 |
| e9baf2308532b03617599ca812f946a9 | ok | 26,543 | 1 | 1 | 1 |
| 92cab02ec551467ef4b3a822cc90fcb7 | ok | 15,194 | 1 | 1 | 1 |
| f05d4aba1dcbfc9b291ccae0f00c3790 | ok | 20,644 | 1 | 1 | 1 |
| 2201b6820b7006526b893d3406de7673 | ok | 25,599 | 1 | 1 | 1 |
| e4e8da5fc38babb3c4ef43290c19d267 | ok | 3,193 | 1 | 1 | 1 |
| 618bee57d4aefa57638a3c9f7af1d747 | ok | 763 | 1 | 1 | 1 |
| 4d7cab34d517eefa820a0b3f8102e8af | ok | 6,921 | 1 | 1 | 1 |
| 33e8451b195e79734be3565e59b9ab5d | ok | 23,608 | 1 | 1 | 1 |
| ade79a056978a9859df887e0b1b4f861 | ok | 8,052 | 1 | 1 | 1 |
| 697a60eaa81b32c57ae627c508f7598d | ok | 26,182 | 1 | 1 | 1 |
| fa23c129f432b0324b9f88cea99ad973 | ok | 15,106 | 1 | 1 | 1 |
| 9d2e06604455a2b1acfe598a2b61e713 | ok | 14,196 | 1 | 1 | 1 |
| 83040ced85dab8b251020f21c991fc29 | http_404 | none | 1 | 0 | 1 |
| cc14a590451945f5b33615bb0ba1b987 | http_404 | none | 1 | 0 | 1 |
| 19fd51a5168df8ff2ebb45afc530c28d | http_404 | none | 1 | 0 | 1 |
| 733c18e4bf01e3876447c64932123b77 | http_404 | none | 1 | 0 | 1 |
| de419b7b04875d1a553d66c0747318b8 | http_404 | none | 1 | 0 | 1 |


## Alignment check on the full embedding matrix

| check | value |
|---|---|
| matrix shape | 29529 x 512 |
| valid mask equals status == ok | 1 |
| valid rows with norm 1.0 | 29,390 |
| valid rows total | 29,390 |
| invalid rows with zero vector | 139 |
| invalid rows total | 139 |


## Near-duplicate groups and valid embeddings

| metric | value |
|---|---|
| near-duplicate groups with 2+ rows | 133 |
| groups whose members all have valid embeddings | 130 |
| share of groups | 0.977 |


## Near-duplicate groups in image space (URL-based groups, no thresholds applied)

| measure | n | min | median | max |
|---|---|---|---|---|
| pHash Hamming, all member pairs | 162 | 0 | 0 | 0 |
| CLIP cosine, all member pairs | 162 | 1 | 1 | 1 |
| pHash Hamming, worst pair per group (max) | 130 | 0 | 0 | 0 |
| CLIP cosine, worst pair per group (min) | 130 | 1 | 1 | 1 |
