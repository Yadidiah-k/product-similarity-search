import time
from pathlib import Path

import numpy as np
import pandas as pd

from copurchase import collect_target_positions, split_queries
from features import NEIGHBOUR_COUNT, NEIGHBOUR_KS, QueryPool, build_query_pool, compute_nearest_neighbours
from learning import (
    read_boosted_importances, read_logistic_coefficients, train_boosted_model, train_logistic_model,
)
from metrics import measure_pool_recall, measure_pools, measure_retrieval_recall
from similarity.config import get_settings
from similarity.scoring import compute_neutral_rating
from strategies import (
    make_boosted_scorer, make_logistic_scorer, make_neighbour_scorer, score_drop_missing,
    score_pool_mean, score_text_only,
)

SEEDS = (0, 1, 2, 3, 4)
METRIC_NAMES = ["recall@10", "hit@10", "MRR"]


def load_inputs() -> tuple[pd.DataFrame, np.ndarray]:
    products = pd.read_parquet("artifacts/products.parquet")
    embeddings = np.load("artifacts/text_embeddings.npy")
    return products, embeddings


def build_all_pools(products: pd.DataFrame, embeddings: np.ndarray, targets: dict[int, set[int]]) -> list[QueryPool]:
    neighbours = compute_nearest_neighbours(embeddings, NEIGHBOUR_COUNT)
    pools = []
    started = time.perf_counter()
    for count, (query, positions) in enumerate(sorted(targets.items()), start=1):
        pools.append(build_query_pool(products, embeddings, neighbours, query, positions))
        if count % 1000 == 0:
            print(f"pools {count}/{len(targets)} {time.perf_counter() - started:.0f}s", flush=True)
    return pools


def compute_bonuses(products: pd.DataFrame, pools: list[QueryPool]) -> list[np.ndarray]:
    settings = get_settings()
    neutral = compute_neutral_rating(products)
    rating = products["rating_adjusted"].to_numpy()
    return [settings.quality_bonus_strength * (rating[pool.pool] - neutral) for pool in pools]


def score_all(pools: list[QueryPool], scorer) -> list[np.ndarray]:
    return [scorer(pool) for pool in pools]


def add_bonus(scores: list[np.ndarray], bonuses: list[np.ndarray]) -> list[np.ndarray]:
    return [score + bonus for score, bonus in zip(scores, bonuses)]


def pick_by_index(items: list, indices: np.ndarray) -> list:
    return [items[i] for i in indices]


def choose_neighbour_k(pools: list[QueryPool], scores_by_k: dict[int, list[np.ndarray]], train: np.ndarray) -> int:
    train_pools = pick_by_index(pools, train)
    recalls = {
        k: measure_pools(train_pools, pick_by_index(scores, train))[:, 0].mean()
        for k, scores in scores_by_k.items()
    }
    return max(recalls, key=recalls.get)


def summarise_rows(rows: np.ndarray, has_brand: np.ndarray) -> list[float]:
    return list(rows.mean(axis=0)) + [rows[has_brand, 0].mean(), rows[~has_brand, 0].mean()]


def evaluate_seed(pools, bonuses, fixed_scores, scores_by_k, seed):
    queries = np.arange(len(pools))
    train, test = split_queries(queries, seed)
    train_pools, test_pools = pick_by_index(pools, train), pick_by_index(pools, test)
    best_k = choose_neighbour_k(pools, scores_by_k, train)
    logistic = train_logistic_model(train_pools)
    boosted = train_boosted_model(train_pools, seed)
    scores = dict(fixed_scores)
    scores["d_neighbour_k"] = scores_by_k[best_k]
    scores["d_neighbour_k+bonus"] = add_bonus(scores_by_k[best_k], bonuses)
    scores["e_logistic"] = score_all(pools, make_logistic_scorer(logistic))
    scores["e_lightgbm"] = score_all(pools, make_boosted_scorer(boosted))
    has_brand = np.array([pool.has_brand for pool in test_pools])
    table = {
        name: summarise_rows(measure_pools(test_pools, pick_by_index(value, test)), has_brand)
        for name, value in scores.items()
    }
    extras = {
        "best_k": best_k, "test_size": len(test), "has_brand": int(has_brand.sum()),
        "retrieval_recall": measure_retrieval_recall(test_pools).mean(),
        "pool_recall": measure_pool_recall(test_pools).mean(),
        "logistic": read_logistic_coefficients(logistic), "boosted": read_boosted_importances(boosted),
    }
    return table, extras


def build_fixed_scores(pools, bonuses) -> dict[str, list[np.ndarray]]:
    text, drop, mean = score_all(pools, score_text_only), score_all(pools, score_drop_missing), score_all(pools, score_pool_mean)
    return {
        "a_text_only": text, "a_text_only+bonus": add_bonus(text, bonuses),
        "b_drop_renormalise": drop, "b_drop_renormalise+bonus": add_bonus(drop, bonuses),
        "c_pool_mean": mean, "c_pool_mean+bonus": add_bonus(mean, bonuses),
    }


def aggregate_seeds(tables: list[dict[str, list[float]]]) -> pd.DataFrame:
    columns = METRIC_NAMES + ["recall@10 brand", "recall@10 no brand"]
    rows = {}
    for name in tables[0]:
        values = np.array([table[name] for table in tables])
        rows[name] = [f"{m:.4f} +- {s:.4f}" for m, s in zip(values.mean(axis=0), values.std(axis=0, ddof=1))]
    return pd.DataFrame(rows, index=columns).T


def compute_paired_differences(tables: list[dict[str, list[float]]], baseline: str) -> pd.DataFrame:
    rows = {}
    for name in tables[0]:
        diffs = np.array([table[name][0] - table[baseline][0] for table in tables])
        rows[name] = [f"{diffs.mean():+.4f}", f"{diffs.std(ddof=1):.4f}"]
    return pd.DataFrame(rows, index=["mean diff recall@10", "std over seeds"]).T


def average_dicts(dicts: list[dict[str, float]]) -> pd.DataFrame:
    frame = pd.DataFrame(dicts)
    return pd.DataFrame({"mean": frame.mean(), "std": frame.std(ddof=1)})


def main() -> None:
    products, embeddings = load_inputs()
    targets = collect_target_positions(products)
    print(f"evaluation queries: {len(targets)}, target pairs: {sum(len(v) for v in targets.values())}", flush=True)
    pools = build_all_pools(products, embeddings, targets)
    bonuses = compute_bonuses(products, pools)
    fixed_scores = build_fixed_scores(pools, bonuses)
    scores_by_k = {k: score_all(pools, make_neighbour_scorer(k)) for k in NEIGHBOUR_KS}
    tables, extras = [], []
    for seed in SEEDS:
        table, extra = evaluate_seed(pools, bonuses, fixed_scores, scores_by_k, seed)
        tables.append(table)
        extras.append(extra)
        print(f"seed {seed}: k={extra['best_k']} test queries={extra['test_size']}", flush=True)
    print("\nchosen k per seed:", [e["best_k"] for e in extras])
    print("test queries per seed:", extras[0]["test_size"], "with brand:", [e["has_brand"] for e in extras])
    print("retrieval recall@200 (before filter):", np.mean([e["retrieval_recall"] for e in extras]))
    print("pool recall (after gender filter):", np.mean([e["pool_recall"] for e in extras]))
    print("\n", aggregate_seeds(tables).to_string())
    print("\npaired difference vs b_drop_renormalise\n", compute_paired_differences(tables, "b_drop_renormalise").to_string())
    print("\nlogistic coefficients\n", average_dicts([e["logistic"] for e in extras]).round(3).to_string())
    print("\nlightgbm gain importance (share)\n", average_dicts([e["boosted"] for e in extras]).round(3).to_string())


if __name__ == "__main__":
    main()
