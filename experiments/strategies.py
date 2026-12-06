import numpy as np

from features import FEATURE_NAMES, QueryPool
from similarity.config import get_settings
from similarity.scoring import build_feature_weights

TEXT_COLUMN = FEATURE_NAMES.index("text")


def read_weight_vector() -> np.ndarray:
    weights = build_feature_weights(get_settings())
    return np.array([weights[name] for name in FEATURE_NAMES], dtype=np.float64)


def combine_with_renormalised_weights(features: np.ndarray) -> np.ndarray:
    weights = read_weight_vector()
    available = ~np.isnan(features)
    total = (available * weights).sum(axis=1)
    weighted = (np.nan_to_num(features) * weights).sum(axis=1)
    return np.where(total > 0, weighted / np.where(total > 0, total, 1.0), 0.0)


def score_text_only(pool: QueryPool) -> np.ndarray:
    return pool.features[:, TEXT_COLUMN].astype(np.float64)


def score_drop_missing(pool: QueryPool) -> np.ndarray:
    return combine_with_renormalised_weights(pool.features)


def fill_with_pool_mean(features: np.ndarray) -> np.ndarray:
    filled = features.copy()
    for column in range(features.shape[1]):
        present = ~np.isnan(features[:, column])
        if present.any():
            filled[~present, column] = features[present, column].mean()
    return filled


def score_pool_mean(pool: QueryPool) -> np.ndarray:
    return combine_with_renormalised_weights(fill_with_pool_mean(pool.features))


def fill_with_neighbours(features: np.ndarray, neighbour_fill: np.ndarray) -> np.ndarray:
    return np.where(np.isnan(features), neighbour_fill, features)


def make_neighbour_scorer(k: int):
    def score_neighbours(pool: QueryPool) -> np.ndarray:
        return combine_with_renormalised_weights(fill_with_neighbours(pool.features, pool.neighbour_fills[k]))
    return score_neighbours


def add_missing_indicators(features: np.ndarray) -> np.ndarray:
    return np.hstack([np.nan_to_num(features), np.isnan(features[:, 1:]).astype(np.float32)])


def make_logistic_scorer(model):
    def score_logistic(pool: QueryPool) -> np.ndarray:
        return model.decision_function(add_missing_indicators(pool.features))
    return score_logistic


def make_boosted_scorer(model):
    def score_boosted(pool: QueryPool) -> np.ndarray:
        return model.predict(pool.features)
    return score_boosted
