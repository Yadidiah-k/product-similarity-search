# Scoring with and without the label-suspect flag


## Overall

| variant | recall@10 | hit@10 | MRR |
|---|---|---|---|
| b_drop_renormalise | 0.322 | 0.412 | 0.234 |
| b_drop_renormalise+label_flag | 0.322 | 0.412 | 0.234 |
| c_pool_mean | 0.346 | 0.441 | 0.249 |
| c_pool_mean+label_flag | 0.346 | 0.441 | 0.249 |


## Affected queries only (9401)

| variant | recall@10 | hit@10 | MRR |
|---|---|---|---|
| b_drop_renormalise | 0.328 | 0.413 | 0.236 |
| b_drop_renormalise+label_flag | 0.328 | 0.413 | 0.236 |
| c_pool_mean | 0.353 | 0.443 | 0.252 |
| c_pool_mean+label_flag | 0.352 | 0.443 | 0.252 |


## Paired differences with 95% bootstrap interval

| comparison | scope | queries | mean recall@10 difference | ci low | ci high |
|---|---|---|---|---|---|
| b_drop_renormalise+label_flag minus b_drop_renormalise | all queries | 12,356 | -0 | -0.001 | 0.001 |
| b_drop_renormalise+label_flag minus b_drop_renormalise | affected queries | 9,401 | -0 | -0.001 | 0.001 |
| c_pool_mean+label_flag minus c_pool_mean | all queries | 12,356 | -0 | -0.001 | 0.001 |
| c_pool_mean+label_flag minus c_pool_mean | affected queries | 9,401 | -0 | -0.001 | 0.001 |
