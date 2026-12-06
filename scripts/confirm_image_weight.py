import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from similarity.config import get_settings
from similarity.copurchase import collect_target_positions
from similarity.eda import to_markdown
from similarity.search import SimilaritySearcher

WEIGHTS = (0.0, 0.4, 0.5, 0.6, 0.8, 1.0)
SKIP = 2000
COUNT = 3000
TOP_K = 10
BOOTSTRAP_RESAMPLES = 2000


def measure_query_recalls(searcher: SimilaritySearcher, queries: np.ndarray, targets: dict[int, set[int]]) -> np.ndarray:
    recalls = []
    for query in queries:
        found = searcher.find_similar_products(searcher.products["product_id"].iloc[query], TOP_K)
        positions = {searcher.position_by_product_id[product_id] for product_id in found}
        recalls.append(len(positions & targets[query]) / len(targets[query]))
    return np.array(recalls)


def bootstrap_interval(values: np.ndarray, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = [values[rng.integers(0, len(values), len(values))].mean() for _ in range(BOOTSTRAP_RESAMPLES)]
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


if __name__ == "__main__":
    settings = get_settings()
    base = SimilaritySearcher.from_artifacts(settings)
    targets = collect_target_positions(base.products)
    queries = np.random.default_rng(0).permutation(np.array(sorted(targets)))[SKIP:SKIP + COUNT]
    recalls = {}
    for weight in WEIGHTS:
        searcher = base.with_settings(settings.model_copy(update={"feature_weight_image": weight}))
        recalls[weight] = measure_query_recalls(searcher, queries, targets)
        print(f"weight {weight}: {recalls[weight].mean():.4f}", flush=True)
    rows = []
    for weight in WEIGHTS:
        difference = recalls[weight] - recalls[0.0]
        low, high = bootstrap_interval(difference)
        rows.append((weight, round(recalls[weight].mean(), 4), round(difference.mean(), 4), round(low, 4), round(high, 4)))
    table = pd.DataFrame(rows, columns=["image weight", "recall@10", "diff vs 0", "ci low", "ci high"])
    text = f"# Image weight confirmation on {COUNT} fresh queries\n\n{to_markdown(table)}\n"
    Path("reports/image_weight_confirmation.md").write_text(text, encoding="utf-8")
    print(text)
