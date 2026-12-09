# Sample queries: 100 random products, top 10 each

| Measure | Value |
|---|---|
| Queries | 100 |
| Queries that returned fewer than 10 results | 0 |
| Same child category (when both known) | 0.965 |
| Same gender/age group (when both known) | 0.995 |
| Same brand (queries with a brand) | 0.431 |
| Median result price / query price | 1.00 |
| Results within 2x price of the query | 0.949 |
| Latency p50 / p95 / max (ms) | 4 / 6 / 7 |

The agreement rows are partly circular: category, brand and price are scoring features.
Every result row is in `sample_queries.csv` next to this file.
