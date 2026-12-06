import numpy as np
import pandas as pd

from features import FEATURE_NAMES, POOL_SIZE, QueryPool, retrieve_top_candidates
from similarity.filters import select_compatible_gender_age
from similarity.scoring import score_candidates

SUBSET_SIZE = 4000
SUBSET_SEED = 0


def pick_fixed_queries(targets: dict[int, set[int]]) -> list[int]:
    queries = np.array(sorted(targets))
    chosen = np.random.default_rng(SUBSET_SEED).choice(queries, size=SUBSET_SIZE, replace=False)
    return sorted(chosen.tolist())


def compute_pool_features(products: pd.DataFrame, query: int, pool: np.ndarray, similarity: np.ndarray) -> np.ndarray:
    scored = score_candidates(products, query, pool, similarity[pool])
    return scored.loc[products.index[pool], FEATURE_NAMES].to_numpy(dtype=np.float32)


def filter_by_gender_age(products: pd.DataFrame, query: int, candidates: np.ndarray) -> np.ndarray:
    keep = select_compatible_gender_age(products["gender_age"].iloc[query], products["gender_age"].iloc[candidates])
    return candidates[keep.to_numpy()]


def build_text_pool(products: pd.DataFrame, embeddings: np.ndarray, query: int, targets: set[int]) -> QueryPool:
    similarity = embeddings @ embeddings[query]
    excluded = (products["dup_group"] == products["dup_group"].iloc[query]).to_numpy()
    top = retrieve_top_candidates(similarity, excluded, POOL_SIZE)
    pool = filter_by_gender_age(products, query, top)
    return QueryPool(
        query=query,
        pool=pool,
        features=compute_pool_features(products, query, pool, similarity),
        neighbour_fills={},
        is_target=np.isin(pool, list(targets)),
        target_count=len(targets),
        retrieved_targets=int(np.isin(top, list(targets)).sum()),
        has_brand=bool(pd.notna(products["brand_key"].iloc[query])),
    )


def build_text_pools(products: pd.DataFrame, embeddings: np.ndarray, targets: dict[int, set[int]], queries: list[int]) -> list[QueryPool]:
    return [build_text_pool(products, embeddings, query, targets[query]) for query in queries]
