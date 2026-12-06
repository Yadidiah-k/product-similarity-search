# Image weight tuning

1000 selection and 1000 report queries. Chosen on selection half: 1.0

| image weight | selection recall@10 | report recall@10 | report diff vs 0 | ci low | ci high |
|---|---|---|---|---|---|
| 0 | 0.338 | 0.341 | 0 | 0 | 0 |
| 0.1 | 0.346 | 0.346 | 0.005 | -0.003 | 0.013 |
| 0.25 | 0.351 | 0.35 | 0.009 | -0 | 0.019 |
| 0.4 | 0.358 | 0.357 | 0.017 | 0.005 | 0.028 |
| 0.6 | 0.369 | 0.355 | 0.015 | 0.001 | 0.028 |
| 1 | 0.373 | 0.352 | 0.011 | -0.005 | 0.026 |
