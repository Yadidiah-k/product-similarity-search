import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from copurchase import collect_target_positions
from embedding_pools import build_text_pools, pick_fixed_queries
from embedding_stats import format_difference
from features import QueryPool
from learning import train_boosted_model
from metrics import measure_pools, measure_retrieval_recall
from strategies import make_boosted_scorer, score_pool_mean, score_text_only

EXPERIMENT_DIR = Path("artifacts/experiments")
METRICS = ["recall@10", "hit@10", "MRR"]
VARIANT_FILES = {
    "1 minilm text": EXPERIMENT_DIR / "minilm_text.npy",
    "2 minilm text_clean": EXPERIMENT_DIR / "minilm_text_clean.npy",
    "3 bge-small text": EXPERIMENT_DIR / "bge_small_text.npy",
    "4 mpnet text": EXPERIMENT_DIR / "mpnet_text.npy",
}
BASELINE = "1 minilm text"


def measure_strategy(pools: list[QueryPool], scorer) -> np.ndarray:
    return measure_pools(pools, [scorer(pool) for pool in pools])


def measure_ranker(pools: list[QueryPool]) -> tuple[np.ndarray, np.ndarray]:
    order = np.random.default_rng(0).permutation(len(pools))
    train, test = np.sort(order[: len(pools) // 2]), np.sort(order[len(pools) // 2:])
    model = train_boosted_model([pools[i] for i in train], 0)
    test_pools = [pools[i] for i in test]
    return test, measure_strategy(test_pools, make_boosted_scorer(model))


def measure_variant(products: pd.DataFrame, path: Path, targets, queries) -> dict:
    pools = build_text_pools(products, np.load(path), targets, queries)
    test, ranker = measure_ranker(pools)
    before = measure_retrieval_recall(pools)
    after = np.array([pool.is_target.sum() / pool.target_count for pool in pools])
    return {
        "retrieval_before_filter": before, "retrieval_after_filter": after,
        "text_only": measure_strategy(pools, score_text_only),
        "pool_mean": measure_strategy(pools, score_pool_mean),
        "lightgbm": ranker, "lightgbm_test_index": test,
    }


def summarise_columns(rows: np.ndarray) -> list[str]:
    return [f"{value:.4f}" for value in rows.mean(axis=0)]


def build_ranking_table(results: dict[str, dict]) -> pd.DataFrame:
    rows = {}
    for name, result in results.items():
        for strategy in ("text_only", "pool_mean", "lightgbm (test half)"):
            key = "lightgbm" if strategy.startswith("lightgbm") else strategy
            rows[(name, strategy)] = summarise_columns(result[key])
    return pd.DataFrame(rows, index=METRICS).T


def build_retrieval_table(results: dict[str, dict]) -> pd.DataFrame:
    return pd.DataFrame(
        {name: [f"{r['retrieval_before_filter'].mean():.4f}", f"{r['retrieval_after_filter'].mean():.4f}"] for name, r in results.items()},
        index=["recall@200 before filter", "recall@200 after filter"],
    ).T


def build_difference_table(results: dict[str, dict]) -> pd.DataFrame:
    base = results[BASELINE]
    rows = {}
    for name, result in results.items():
        if name == BASELINE:
            continue
        for key in ("retrieval_before_filter", "retrieval_after_filter"):
            rows[(name, key)] = [format_difference(result[key], base[key]), "", ""]
        for key in ("text_only", "pool_mean", "lightgbm"):
            rows[(name, key)] = [format_difference(result[key][:, i], base[key][:, i]) for i in range(3)]
    return pd.DataFrame(rows, index=METRICS).T


def main() -> None:
    products = pd.read_parquet("artifacts/products.parquet")
    targets = collect_target_positions(products)
    queries = pick_fixed_queries(targets)
    names = [n for n in VARIANT_FILES if VARIANT_FILES[n].exists()]
    results = {}
    for name in names:
        results[name] = measure_variant(products, VARIANT_FILES[name], targets, queries)
        print("done", name, flush=True)
    print(build_retrieval_table(results).to_string())
    print(build_ranking_table(results).to_string())
    print(build_difference_table(results).to_string())
    np.savez(EXPERIMENT_DIR / "task_a_results.npz", **{f"{n}|{k}": v for n, r in results.items() for k, v in r.items()})


if __name__ == "__main__":
    main()
