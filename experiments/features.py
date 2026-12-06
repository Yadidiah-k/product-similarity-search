from dataclasses import dataclass

import numpy as np
import pandas as pd

from similarity.config import get_settings
from similarity.filters import select_compatible_gender_age
from similarity.scoring import score_candidates

FEATURE_NAMES = ["text", "category", "brand", "color", "fabric", "price", "weight"]
NEIGHBOUR_COUNT = 50
NEIGHBOUR_KS = (5, 10, 20, 50)
POOL_SIZE = 200


@dataclass
class QueryPool:
    query: int
    pool: np.ndarray
    features: np.ndarray
    neighbour_fills: dict[int, np.ndarray]
    is_target: np.ndarray
    target_count: int
    retrieved_targets: int
    has_brand: bool


def compute_nearest_neighbours(embeddings: np.ndarray, count: int, chunk: int = 2000) -> np.ndarray:
    result = np.empty((len(embeddings), count), dtype=np.int32)
    for start in range(0, len(embeddings), chunk):
        block = embeddings[start:start + chunk] @ embeddings.T
        block[np.arange(len(block)), np.arange(start, start + len(block))] = -np.inf
        top = np.argpartition(-block, count, axis=1)[:, :count]
        order = np.argsort(-np.take_along_axis(block, top, axis=1), axis=1)
        result[start:start + len(block)] = np.take_along_axis(top, order, axis=1)
    return result


def retrieve_top_candidates(similarity: np.ndarray, excluded: np.ndarray, size: int) -> np.ndarray:
    masked = np.where(excluded, -np.inf, similarity)
    top = np.argpartition(-masked, size)[:size]
    return top[np.argsort(-masked[top], kind="stable")]


def compute_catalog_scores(products: pd.DataFrame, query: int, similarity: np.ndarray) -> np.ndarray:
    scored = score_candidates(products, query, np.arange(len(products)), similarity)
    return scored.sort_index()[FEATURE_NAMES].to_numpy(dtype=np.float32)


def fill_from_neighbours(catalog_scores: np.ndarray, neighbours: np.ndarray, query: int, k: int) -> np.ndarray:
    values = catalog_scores[neighbours]
    values[neighbours == query] = np.nan
    valid = ~np.isnan(values)
    used = valid & (np.cumsum(valid, axis=1) <= k)
    total = np.where(used, values, 0.0).sum(axis=1)
    count = used.sum(axis=1)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan).astype(np.float32)


def build_query_pool(
    products: pd.DataFrame,
    embeddings: np.ndarray,
    neighbours: np.ndarray,
    query: int,
    targets: set[int],
) -> QueryPool:
    similarity = embeddings @ embeddings[query]
    excluded = (products["dup_group"] == products["dup_group"].iloc[query]).to_numpy()
    top = retrieve_top_candidates(similarity, excluded, POOL_SIZE)
    keep = select_compatible_gender_age(products["gender_age"].iloc[query], products["gender_age"].iloc[top]).to_numpy()
    pool = top[keep]
    catalog_scores = compute_catalog_scores(products, query, similarity)
    pool_neighbours = neighbours[pool]
    fills = {k: fill_from_neighbours(catalog_scores, pool_neighbours, query, k) for k in NEIGHBOUR_KS}
    return QueryPool(
        query=query,
        pool=pool,
        features=catalog_scores[pool],
        neighbour_fills=fills,
        is_target=np.isin(pool, list(targets)),
        target_count=len(targets),
        retrieved_targets=int(np.isin(top, list(targets)).sum()),
        has_brand=bool(pd.notna(products["brand_key"].iloc[query])),
    )
