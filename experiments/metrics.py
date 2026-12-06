from dataclasses import dataclass

import numpy as np

from features import QueryPool

TOP_K = 10


@dataclass
class QueryMetrics:
    recall: float
    hit: float
    reciprocal_rank: float


def rank_pool(scores: np.ndarray) -> np.ndarray:
    return np.argsort(-scores, kind="stable")


def measure_query(pool: QueryPool, scores: np.ndarray) -> QueryMetrics:
    ranked_targets = pool.is_target[rank_pool(scores)]
    hits = int(ranked_targets[:TOP_K].sum())
    first = np.flatnonzero(ranked_targets)
    return QueryMetrics(
        recall=hits / pool.target_count,
        hit=float(hits > 0),
        reciprocal_rank=float(1.0 / (first[0] + 1)) if len(first) else 0.0,
    )


def measure_pools(pools: list[QueryPool], scores: list[np.ndarray]) -> np.ndarray:
    rows = [measure_query(pool, score) for pool, score in zip(pools, scores)]
    return np.array([[row.recall, row.hit, row.reciprocal_rank] for row in rows])


def measure_retrieval_recall(pools: list[QueryPool]) -> np.ndarray:
    return np.array([pool.retrieved_targets / pool.target_count for pool in pools])


def measure_pool_recall(pools: list[QueryPool]) -> np.ndarray:
    return np.array([pool.is_target.sum() / pool.target_count for pool in pools])
