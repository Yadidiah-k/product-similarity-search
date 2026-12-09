import json
from pathlib import Path

import numpy as np
import pandas as pd

SAMPLE_SIZE = 20000
SEED = 7

product_ids = pd.read_parquet("artifacts/products.parquet")["product_id"].to_numpy()
sample = np.random.default_rng(SEED).choice(product_ids, SAMPLE_SIZE, replace=False).tolist()
Path("loadtest/ids.json").write_text(json.dumps(sample))
print(f"Wrote {len(sample)} product ids to loadtest/ids.json")
