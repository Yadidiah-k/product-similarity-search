from pathlib import Path

import numpy as np
import pandas as pd

from copurchase import collect_target_positions
from embedding_pools import build_text_pools, filter_by_gender_age, pick_fixed_queries
from embedding_stats import format_difference
from features import QueryPool, retrieve_top_candidates
from metrics import measure_pools
from similarity.image_steps import load_image_embeddings

TEXT_PATH = Path("artifacts/experiments/minilm_text.npy")
WEIGHTS = (0.0, 0.1, 0.25, 0.5, 1.0)
UNION_SIZE = 100
METRICS = ["recall@10", "hit@10", "MRR"]


def compute_image_similarity(images: np.ndarray, valid: np.ndarray, query: int, candidates: np.ndarray) -> np.ndarray:
    if not valid[query]:
        return np.zeros(len(candidates), dtype=np.float32)
    return np.where(valid[candidates], images[candidates] @ images[query], 0.0).astype(np.float32)


def score_with_image(pool: QueryPool, image_similarity: np.ndarray, weight: float) -> np.ndarray:
    return pool.features[:, 0] + weight * image_similarity


def measure_weights(pools, image_similarities) -> dict[float, np.ndarray]:
    return {
        weight: measure_pools(pools, [score_with_image(p, s, weight) for p, s in zip(pools, image_similarities)])
        for weight in WEIGHTS
    }


def build_weight_table(results: dict[float, np.ndarray]) -> pd.DataFrame:
    rows = {}
    for weight, values in results.items():
        diffs = ["baseline"] * 3 if weight == 0.0 else [format_difference(values[:, i], results[0.0][:, i]) for i in range(3)]
        rows[weight] = [f"{v:.4f}" for v in values.mean(axis=0)] + diffs
    return pd.DataFrame(rows, index=METRICS + [f"diff {m}" for m in METRICS]).T


def retrieve_union(products, text_sim, images, valid, query, excluded) -> tuple[np.ndarray, np.ndarray]:
    text_top = retrieve_top_candidates(text_sim, excluded, 2 * UNION_SIZE)
    text_half = text_top[:UNION_SIZE]
    if not valid[query]:
        return text_top, text_half
    image_sim = np.where(valid, images @ images[query], -np.inf)
    image_top = retrieve_top_candidates(image_sim, excluded | ~valid, UNION_SIZE)
    return text_top, np.union1d(text_half, image_top)


def measure_union(products, text, images, valid, targets, queries) -> np.ndarray:
    rows = []
    for query in queries:
        excluded = (products["dup_group"] == products["dup_group"].iloc[query]).to_numpy()
        text_top, union = retrieve_union(products, text @ text[query], images, valid, query, excluded)
        goal = np.array(list(targets[query]))
        rows.append([
            np.isin(goal, text_top).mean(), np.isin(goal, filter_by_gender_age(products, query, text_top)).mean(),
            np.isin(goal, union).mean(), np.isin(goal, filter_by_gender_age(products, query, union)).mean(),
            len(union),
        ])
    return np.array(rows)


def build_union_table(rows: np.ndarray) -> pd.DataFrame:
    names = ["text top-200 before filter", "text top-200 after filter", "union before filter", "union after filter"]
    cells = [f"{rows[:, i].mean():.4f}" for i in range(4)]
    diffs = ["", ""] + [format_difference(rows[:, i], rows[:, i - 2]) for i in (2, 3)]
    table = pd.DataFrame({"recall": cells, "diff vs text top-200": diffs}, index=names)
    table.loc["mean union size"] = [f"{rows[:, 4].mean():.1f}", ""]
    return table


def main() -> None:
    products = pd.read_parquet("artifacts/products_with_images.parquet")
    assert (products["product_id"] == pd.read_parquet("artifacts/products.parquet")["product_id"]).all()
    images, valid = load_image_embeddings(products)
    targets = collect_target_positions(products)
    queries = pick_fixed_queries(targets)
    text = np.load(TEXT_PATH)
    pools = build_text_pools(products, text, targets, queries)
    similarities = [compute_image_similarity(images, valid, p.query, p.pool) for p in pools]
    print("queries with valid image:", int(valid[queries].sum()), "of", len(queries))
    print(build_weight_table(measure_weights(pools, similarities)).to_string())
    print(build_union_table(measure_union(products, text, images, valid, targets, queries)).to_string())


if __name__ == "__main__":
    main()
