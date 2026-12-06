from __future__ import annotations

import time

import numpy as np
import pandas as pd

from similarity.config import Settings
from similarity.copurchase import collect_target_positions
from similarity.eda import to_markdown
from similarity.filters import COMPATIBLE_GROUPS
from similarity.search import SimilaritySearcher


def sample_random_queries(products: pd.DataFrame, count: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).choice(len(products), size=count, replace=False)


def sample_queries_across_categories(products: pd.DataFrame, count: int, seed: int, min_category_size: int = 100) -> np.ndarray:
    rng = np.random.default_rng(seed)
    sizes = products["child_category"].value_counts()
    categories = rng.permutation(sizes[sizes >= min_category_size].index.to_numpy())[:count]
    return np.array([rng.choice(np.flatnonzero((products["child_category"] == category).to_numpy())) for category in categories])


def collect_top_results(searcher: SimilaritySearcher, query_positions: np.ndarray, top_k: int) -> pd.DataFrame:
    frames = []
    for query in query_positions:
        ranked = searcher.rank_similar_products(searcher.products["product_id"].iloc[query], top_k)
        frames.append(
            pd.DataFrame(
                {"query": query, "rank": np.arange(1, len(ranked) + 1), "result": ranked.index.to_numpy(), "score": ranked["final_score"].to_numpy()}
            )
        )
    return pd.concat(frames, ignore_index=True)


def attach_pair_columns(results: pd.DataFrame, products: pd.DataFrame, column: str) -> pd.DataFrame:
    return results.assign(
        query_value=products[column].to_numpy()[results["query"]],
        result_value=products[column].to_numpy()[results["result"]],
    )


def compute_same_value_rate(results: pd.DataFrame, products: pd.DataFrame, column: str) -> float:
    pairs = attach_pair_columns(results, products, column)
    known = pairs["query_value"].notna() & pairs["result_value"].notna()
    return float((pairs.loc[known, "query_value"] == pairs.loc[known, "result_value"]).mean())


def compute_compatible_gender_rate(results: pd.DataFrame, products: pd.DataFrame) -> float:
    pairs = attach_pair_columns(results, products, "gender_age")
    known = pairs["query_value"].notna() & pairs["result_value"].notna()
    compatible = [
        result in COMPATIBLE_GROUPS.get(query, {query})
        for query, result in zip(pairs.loc[known, "query_value"], pairs.loc[known, "result_value"])
    ]
    return float(np.mean(compatible))


def compute_median_price_gap(results: pd.DataFrame, products: pd.DataFrame) -> float:
    pairs = attach_pair_columns(results, products, "price")
    known = pairs["query_value"].notna() & pairs["result_value"].notna()
    gaps = np.abs(np.log(pairs.loc[known, "result_value"].astype(float)) - np.log(pairs.loc[known, "query_value"].astype(float)))
    return float(np.median(gaps))


def compute_distinct_group_rate(results: pd.DataFrame, products: pd.DataFrame) -> float:
    groups = products["dup_group"].to_numpy()[results["result"]]
    per_query = pd.Series(groups).groupby(results["query"].to_numpy()).agg(lambda g: g.nunique() / len(g))
    return float(per_query.mean())


def compute_full_list_rate(results: pd.DataFrame, query_count: int, top_k: int) -> float:
    return float((results.groupby("query").size() == top_k).sum() / query_count)


def compute_copurchase_recall(results: pd.DataFrame, targets: dict[int, set[int]]) -> tuple[float, int]:
    recalls = []
    for query, group in results.groupby("query"):
        if query in targets:
            recalls.append(len(set(group["result"]) & targets[query]) / len(targets[query]))
    return (float(np.mean(recalls)) if recalls else float("nan")), len(recalls)


def measure_latency_ms(searcher: SimilaritySearcher, query_positions: np.ndarray, top_k: int) -> tuple[float, float]:
    durations = []
    for query in query_positions:
        started = time.perf_counter()
        searcher.find_similar_products(searcher.products["product_id"].iloc[query], top_k)
        durations.append(1000 * (time.perf_counter() - started))
    return float(np.percentile(durations, 50)), float(np.percentile(durations, 95))


def evaluate_searcher(searcher: SimilaritySearcher, query_positions: np.ndarray, top_k: int, targets: dict[int, set[int]]) -> dict[str, float]:
    products = searcher.products
    results = collect_top_results(searcher, query_positions, top_k)
    recall, recall_queries = compute_copurchase_recall(results, targets)
    median_ms, p95_ms = measure_latency_ms(searcher, query_positions, top_k)
    branded = results[products["brand_key"].to_numpy()[results["query"]] != None]
    return {
        f"same browsenode @{top_k}": compute_same_value_rate(results, products.assign(node=products["browsenode_filled"]), "node"),
        f"same child category @{top_k}": compute_same_value_rate(results, products, "child_category"),
        f"compatible gender/age @{top_k}": compute_compatible_gender_rate(results, products),
        f"same brand @{top_k} (queries with a brand)": compute_same_value_rate(branded, products, "brand_key"),
        "median |log price gap|": compute_median_price_gap(results, products),
        "distinct near-dup groups per list": compute_distinct_group_rate(results, products),
        "queries with a full list": compute_full_list_rate(results, len(query_positions), top_k),
        f"co-purchase recall @{top_k}": recall,
        "queries with co-purchase labels": float(recall_queries),
        "latency p50 (ms)": median_ms,
        "latency p95 (ms)": p95_ms,
    }


def build_searcher_variants(base: SimilaritySearcher) -> dict[str, SimilaritySearcher]:
    settings = base.settings
    variants = {
        "text only (cosine)": settings.model_copy(update={"scoring_mode": "text_only"}),
        "weighted, no image": settings.model_copy(update={"scoring_mode": "weighted", "use_image_feature": False}),
        "weighted + image (default)": settings.model_copy(update={"scoring_mode": "weighted", "use_image_feature": True}),
        "weighted + image, exact retrieval": settings.model_copy(update={"retrieval_backend": "exact"}),
    }
    return {name: base.with_settings(variant) for name, variant in variants.items()}


def measure_list_overlap(first: SimilaritySearcher, second: SimilaritySearcher, query_positions: np.ndarray, top_k: int) -> float:
    shared = []
    for query in query_positions:
        product_id = first.products["product_id"].iloc[query]
        shared.append(len(set(first.find_similar_products(product_id, top_k)) & set(second.find_similar_products(product_id, top_k))) / top_k)
    return float(np.mean(shared))


def build_inspection_table(searcher: SimilaritySearcher, query: int, top_k: int) -> pd.DataFrame:
    products = searcher.products
    ranked = searcher.rank_similar_products(products["product_id"].iloc[query], top_k)
    shown = products.loc[ranked.index, ["name", "brand", "price", "gender_age", "child_category"]].copy()
    shown["name"] = shown["name"].str.slice(0, 70)
    shown.insert(0, "rank", np.arange(1, len(shown) + 1))
    shown["score"] = ranked["final_score"].round(3).to_numpy()
    return shown


def render_evaluation_report(metrics_by_variant: dict[str, dict[str, float]], inspection: list[tuple[str, pd.DataFrame]]) -> str:
    table = pd.DataFrame(metrics_by_variant).round(3).rename_axis("metric").reset_index()
    parts = ["# Evaluation\n", "## Metrics by scoring variant\n", to_markdown(table), "\n## Top results for inspection (default scoring)\n"]
    for title, frame in inspection:
        parts.append(f"\n**{title}**\n\n{to_markdown(frame)}\n")
    return "\n".join(parts)
