import os

os.environ["SIM_USE_LABEL_RELIABILITY"] = "false"

import dataclasses
import time
from pathlib import Path

import numpy as np
import pandas as pd

from features import FEATURE_NAMES, NEIGHBOUR_COUNT, QueryPool, build_query_pool, compute_nearest_neighbours
from metrics import measure_pools
from similarity.copurchase import collect_target_positions
from similarity.eda import to_markdown
from strategies import score_drop_missing, score_pool_mean

CATEGORY_COLUMN = FEATURE_NAMES.index("category")
BOOTSTRAP_RESAMPLES = 2000
METRIC_NAMES = ["recall@10", "hit@10", "MRR"]


def apply_label_reliability(pool: QueryPool, reliability: np.ndarray) -> QueryPool:
    features = pool.features.copy()
    category = features[:, CATEGORY_COLUMN]
    prior = np.nanmean(category) if np.isfinite(category).any() else np.nan
    pair_reliability = reliability[pool.pool] * reliability[pool.query]
    shrunk = pair_reliability * category + (1 - pair_reliability) * prior
    features[:, CATEGORY_COLUMN] = np.where(np.isnan(category) | np.isnan(prior), category, shrunk)
    return dataclasses.replace(pool, features=features)


def build_pools(products: pd.DataFrame, embeddings: np.ndarray, targets: dict[int, set[int]]) -> list[QueryPool]:
    neighbours = compute_nearest_neighbours(embeddings, NEIGHBOUR_COUNT)
    pools = []
    started = time.perf_counter()
    for count, (query, positions) in enumerate(sorted(targets.items()), start=1):
        pools.append(build_query_pool(products, embeddings, neighbours, query, positions))
        if count % 1000 == 0:
            print(f"pools {count}/{len(targets)} {time.perf_counter() - started:.0f}s", flush=True)
    return pools


def score_pools(pools: list[QueryPool], scorer) -> list[np.ndarray]:
    return [scorer(pool) for pool in pools]


def bootstrap_mean_interval(values: np.ndarray, seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    means = [values[rng.integers(0, len(values), len(values))].mean() for _ in range(BOOTSTRAP_RESAMPLES)]
    low, high = np.percentile(means, [2.5, 97.5])
    return float(values.mean()), float(low), float(high)


def summarise_variant(rows: np.ndarray, mask: np.ndarray) -> list[float]:
    return list(rows[mask].mean(axis=0))


def build_comparison_tables(pools, results: dict[str, np.ndarray], affected: np.ndarray) -> list[tuple[str, pd.DataFrame]]:
    everyone = np.ones(len(pools), dtype=bool)
    overall = pd.DataFrame(
        {name: summarise_variant(rows, everyone) for name, rows in results.items()}, index=METRIC_NAMES
    ).T.rename_axis("variant").reset_index()
    subset = pd.DataFrame(
        {name: summarise_variant(rows, affected) for name, rows in results.items()}, index=METRIC_NAMES
    ).T.rename_axis("variant").reset_index()
    pairs = [("b_drop_renormalise", "b_drop_renormalise+label_flag"), ("c_pool_mean", "c_pool_mean+label_flag")]
    difference_rows = []
    for baseline, variant in pairs:
        for scope, mask in (("all queries", everyone), ("affected queries", affected)):
            difference = results[variant][mask, 0] - results[baseline][mask, 0]
            mean, low, high = bootstrap_mean_interval(difference)
            difference_rows.append((f"{variant} minus {baseline}", scope, int(mask.sum()), round(mean, 5), round(low, 5), round(high, 5)))
    differences = pd.DataFrame(
        difference_rows, columns=["comparison", "scope", "queries", "mean recall@10 difference", "ci low", "ci high"]
    )
    return [("Overall", overall), (f"Affected queries only ({int(affected.sum())})", subset), ("Paired differences with 95% bootstrap interval", differences)]


def main() -> None:
    products = pd.read_parquet("artifacts/products.parquet")
    embeddings = np.load("artifacts/text_embeddings.npy")
    targets = collect_target_positions(products)
    print(f"evaluation queries: {len(targets)}", flush=True)
    pools = build_pools(products, embeddings, targets)
    reliability = products["label_reliability"].to_numpy()
    pools_with_flag = [apply_label_reliability(pool, reliability) for pool in pools]
    results = {
        "b_drop_renormalise": measure_pools(pools, score_pools(pools, score_drop_missing)),
        "b_drop_renormalise+label_flag": measure_pools(pools_with_flag, score_pools(pools_with_flag, score_drop_missing)),
        "c_pool_mean": measure_pools(pools, score_pools(pools, score_pool_mean)),
        "c_pool_mean+label_flag": measure_pools(pools_with_flag, score_pools(pools_with_flag, score_pool_mean)),
    }
    affected = np.array([
        reliability[pool.query] < 1 or bool((reliability[pool.pool] < 1).any()) for pool in pools
    ])
    parts = ["# Scoring with and without the label-suspect flag\n"]
    for title, table in build_comparison_tables(pools, results, affected):
        parts.append(f"\n## {title}\n\n{to_markdown(table)}\n")
    report = "\n".join(parts)
    Path("reports").mkdir(exist_ok=True)
    Path("reports/label_flag_comparison.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
