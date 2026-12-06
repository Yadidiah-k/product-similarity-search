import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from similarity.config import get_settings
from similarity.copurchase import collect_target_positions
from similarity.eda import to_markdown
from similarity.search import SimilaritySearcher

WEIGHTS = (0.0, 0.1, 0.25, 0.4, 0.6, 1.0)
QUERY_COUNT = 2000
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
    rng = np.random.default_rng(0)
    queries = rng.permutation(np.array(sorted(targets)))[:QUERY_COUNT]
    selection, report = queries[: QUERY_COUNT // 2], queries[QUERY_COUNT // 2:]
    recalls = {}
    for weight in WEIGHTS:
        searcher = base.with_settings(settings.model_copy(update={"feature_weight_image": weight}))
        recalls[weight] = (measure_query_recalls(searcher, selection, targets), measure_query_recalls(searcher, report, targets))
        print(f"weight {weight}: selection {recalls[weight][0].mean():.4f} report {recalls[weight][1].mean():.4f}", flush=True)
    best = max(WEIGHTS, key=lambda weight: recalls[weight][0].mean())
    rows = []
    for weight in WEIGHTS:
        difference = recalls[weight][1] - recalls[0.0][1]
        low, high = bootstrap_interval(difference)
        rows.append((weight, round(recalls[weight][0].mean(), 4), round(recalls[weight][1].mean(), 4), round(difference.mean(), 4), round(low, 4), round(high, 4)))
    table = pd.DataFrame(rows, columns=["image weight", "selection recall@10", "report recall@10", "report diff vs 0", "ci low", "ci high"])
    text = f"# Image weight tuning\n\n{QUERY_COUNT // 2} selection and {QUERY_COUNT // 2} report queries. Chosen on selection half: {best}\n\n{to_markdown(table)}\n"
    Path("reports/image_weight_tuning.md").write_text(text, encoding="utf-8")
    print(text)
