# Evaluation

## Metrics by scoring variant

| metric | text only (cosine) | weighted, no image | weighted + image (default) | weighted + image, exact retrieval |
|---|---|---|---|---|
| same browsenode @5 | 0.849 | 0.938 | 0.928 | 0.93 |
| same child category @5 | 0.931 | 0.969 | 0.967 | 0.969 |
| compatible gender/age @5 | 1 | 1 | 1 | 1 |
| same brand @5 (queries with a brand) | 0.713 | 0.695 | 0.69 | 0.696 |
| median \|log price gap\| | 0.183 | 0.049 | 0.062 | 0.06 |
| distinct near-dup groups per list | 1 | 1 | 1 | 1 |
| queries with a full list | 1 | 1 | 1 | 1 |
| co-purchase recall @5 | 0.177 | 0.167 | 0.194 | 0.21 |
| queries with co-purchase labels | 31 | 31 | 31 | 31 |
| latency p50 (ms) | 29.017 | 35.203 | 29.093 | 30.769 |
| latency p95 (ms) | 51.865 | 59.705 | 47.5 | 49.257 |

## Top results for inspection (default scoring)


**Query: United Colors of Benetton Girls' Dress | None | price 815.0**

| rank | name | brand | price | gender_age | child_category | score |
|---|---|---|---|---|---|---|
| 1 | United Colors of Benetton Girls' Regular Fit Jumpsuit | None | 868 | girls | GirlsDressesJumpsuits | 0.934 |
| 2 | United Colors of Benetton Girl's A-Line Knee-Long Dress | None | 850 | girls | GirlsDressesJumpsuits | 0.925 |
| 3 | United Colors of Benetton Girl's Bubble Hem Knee-Long Dress | None | 844 | girls | GirlsDressesJumpsuits | 0.922 |
| 4 | United Colors of Benetton Girls' Dress | None | 739 | girls | GirlsDressesJumpsuits | 0.907 |
| 5 | United Colors of Benetton Girls' Dress | None | 800 | girls | GirlsDressesJumpsuits | 0.9 |


**Query: Clovia Women's Baby Doll | None | price 429.0**

| rank | name | brand | price | gender_age | child_category | score |
|---|---|---|---|---|---|---|
| 1 | Clovia Women's Satin Babydoll with Lace Neckline | None | 429 | women | WomensBabydolls | 0.876 |
| 2 | Clovia Women's Satin Babydoll with Lacy Back | None | 646 | women | WomensBabydolls | 0.808 |
| 3 | Masha Women's Satin-Baby dolls | None | 322 | women | WomensBabydolls | 0.806 |
| 4 | Clovia Women's Satin Printed Babydoll with Lacy Neck - Blue | None | 449 | women | WomensBabydolls | 0.802 |
| 5 | Fabme Women's Baby Doll | None | 216 | women | WomensBabydolls | 0.8 |


**Query: Prakash Tex Men's Cotton Dhoti (White, 3.60 Meters) | prakash tex | price 650.0**

| rank | name | brand | price | gender_age | child_category | score |
|---|---|---|---|---|---|---|
| 1 | Prakash Tex White dhoti for Men(pack of 1) | None | 555 | men | MensDhoties | 0.826 |
| 2 | Prakasam Cotton Men's Dhoti (3.6 Meters Wide, White) | prakasam cotton | 545 | men | MensDhoties | 0.791 |
| 3 | Ngel Men's Cotton Lungi (White, 2.5 m) - Pack of 2 | ngel | 599 | men | MensDhoties | 0.769 |
| 4 | PRAKASAM COTTON Men's Cotton Dhoti (White, 36) | prakasam cotton | 525 | men | MensDhoties | 0.764 |
| 5 | Mcr Men's Cotton Kassavu Double Mundu Dhoti (White) | mcr | 599 | men | MensDhoties | 0.757 |


**Query: SP AURA Women's Ethnic Feathersoft Cotton Saree with Blouse Piece (Yalina) | sp aura | price 1999.0**

| rank | name | brand | price | gender_age | child_category | score |
|---|---|---|---|---|---|---|
| 1 | SP AURA Women's Ethnic Cotton Saree with Blouse Piece (Anaika Mayuri)  | sp aura | 2,599 | women | WomensSarees | 0.89 |
| 2 | SP AURA Women's Ethnic Feathersoft Cotton Saree with Blouse Piece (Swa | sp aura | - | women | WomensSarees | 0.867 |
| 3 | SP AURA Women's Ethnic Designer Cotton Saree with Blouse Piece (Maanya | sp aura | 1,099 | women | WomensSarees | 0.862 |
| 4 | SP AURA Women's Ethnic Designer Cotton Saree with Blouse Piece (Kriya) | sp aura | - | women | WomensSarees | 0.858 |
| 5 | SP AURA Women's Ethnic Designer Cotton Saree with Blouse Piece (Alina) | sp aura | - | women | WomensSarees | 0.856 |


**Query: Park Avenue Men's Plain Regular Fit Formal Shirt | None | price 1454.0**

| rank | name | brand | price | gender_age | child_category | score |
|---|---|---|---|---|---|---|
| 1 | Park Avenue Men's Plain Regular fit Formal Shirt | None | 1,599 | men | MensFormalShirts | 0.959 |
| 2 | Park Avenue Men's Plain Regular fit Formal Shirt | None | 1,599 | men | MensFormalShirts | 0.951 |
| 3 | Park Avenue Men's Solid Slim Fit Formal Shirt | None | 1,377.6 | men | MensFormalShirts | 0.951 |
| 4 | Park Avenue Men's Plain Regular Fit Formal Shirt | None | 1,150 | men | MensFormalShirts | 0.942 |
| 5 | Park Avenue Men's Plain Slim Fit Formal Shirt | None | 1,340 | men | MensFormalShirts | 0.942 |


**Query: A Wonder Woman Women's Cotton Pyjama Set | a wonder woman | price 650.0**

| rank | name | brand | price | gender_age | child_category | score |
|---|---|---|---|---|---|---|
| 1 | Star Wars Women's Cotton Pyjama Set | None | 729 | women | WomensNightiesNightdresses | 0.73 |
| 2 | Masha Women's Cotton-Top & Pajama set | None | 644 | women | WomensNightiesNightdresses | 0.717 |
| 3 | NIGHTY HOUSE Womens Full Length Cotton Nightwear | nighty house | 669 | women | WomensNightiesNightdresses | 0.712 |
| 4 | ZEYO Women's Cotton Cherry Pink & Navy Blue Trinagle Print Short Night | None | 679 | women | WomensNightiesNightdresses | 0.703 |
| 5 | ZEYO Women's Cotton Navy Blue Short Nighty | None | 699 | women | WomensNightiesNightdresses | 0.697 |


**Query: Majik Women's And Men’s Wool Half Finger Gloves For Winter (Black) | majik | price 249.0**

| rank | name | brand | price | gender_age | child_category | score |
|---|---|---|---|---|---|---|
| 1 | Woolen gloves for Womens | gajraj | 299 | women | WomensClothing | 0.744 |
| 2 | Romano Warm Winter Woolen Hand Gloves for Women | romano | 299 | women | None | 0.718 |
| 3 | ShopOlica Women Cozy Knitted Woolen Winter Hand Gloves Comfy and Warm | shopolica | 299 | women | WomensClothing | 0.717 |
| 4 | Romano Women's Winter Wool Half Finger Gloves Cute Fingerless Gloves M | romano | 299 | women | WomensClothing | 0.715 |
| 5 | Krystle Unisex Wool Touch Screen Magic Knitted Gloves (Multicolour, Fr | krystle | 225 | None | WomensClothing | 0.701 |


**Query: TUNA London Men's Cotton Vest | tuna london | price 350.0**

| rank | name | brand | price | gender_age | child_category | score |
|---|---|---|---|---|---|---|
| 1 | US Polo Association Men's Vest | None | 299 | men | MensUnderwearVests | 0.8 |
| 2 | Puma Men's Cotton Vest | None | 369 | men | MensUnderwearVests | 0.774 |
| 3 | Park Avenue Men's Cotton Vest | None | 350 | men | MensUnderwearVests | 0.767 |
| 4 | KILLER Bodywear Men's Cotton Vest | killer bodywear | 266 | men | MensUnderwearVests | 0.765 |
| 5 | Puma Men's Vest | None | 379 | men | MensUnderwearVests | 0.759 |


**Query: KRAVE Women's Floral Regular Fit Top | None | price 469.0**

| rank | name | brand | price | gender_age | child_category | score |
|---|---|---|---|---|---|---|
| 1 | KRAVE Women's Regular fit Top | None | 529 | women | WomensTops | 0.887 |
| 2 | KRAVE Women's Polka dot Regular fit Top | None | 469 | women | WomensTops | 0.885 |
| 3 | KRAVE Women's Plain Regular fit Top | None | 489 | women | WomensTops | 0.874 |
| 4 | KRAVE Women's Striped Regular Fit Top | None | 519 | women | WomensTops | 0.865 |
| 5 | Serein Women's Floral Regular fit Top | serein | 495 | women | WomensTops | 0.864 |


**Query: People Men's Solid Regular fit T-Shirt | None | price 179.0**

| rank | name | brand | price | gender_age | child_category | score |
|---|---|---|---|---|---|---|
| 1 | People Men's Regular fit T-Shirt | None | 179 | men | MensT_Shirts | 0.875 |
| 2 | People Men's Regular fit T-Shirt | None | 164 | men | MensT_Shirts | 0.868 |
| 3 | People Men's Regular fit T-Shirt | None | 179 | men | MensT_Shirts | 0.865 |
| 4 | People Men's Plain Regular Fit T-Shirt | None | 195 | men | MensT_Shirts | 0.864 |
| 5 | People Men's Regular fit T-Shirt | None | 164 | men | MensT_Shirts | 0.864 |


Top-5 overlap between HNSW and exact retrieval (default scoring, 100 queries): 0.930
