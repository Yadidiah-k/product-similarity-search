import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression

from features import FEATURE_NAMES, QueryPool
from strategies import add_missing_indicators

MISSING_NAMES = [f"missing_{name}" for name in FEATURE_NAMES[1:]]


def select_trainable_pools(pools: list[QueryPool]) -> list[QueryPool]:
    return [pool for pool in pools if pool.is_target.any()]


def stack_features(pools: list[QueryPool]) -> np.ndarray:
    return np.vstack([pool.features for pool in pools])


def stack_labels(pools: list[QueryPool]) -> np.ndarray:
    return np.concatenate([pool.is_target for pool in pools]).astype(int)


def train_logistic_model(pools: list[QueryPool]) -> LogisticRegression:
    trainable = select_trainable_pools(pools)
    inputs = add_missing_indicators(stack_features(trainable))
    model = LogisticRegression(C=1.0, max_iter=2000)
    return model.fit(inputs, stack_labels(trainable))


def train_boosted_model(pools: list[QueryPool], seed: int) -> lgb.LGBMRanker:
    trainable = select_trainable_pools(pools)
    model = lgb.LGBMRanker(
        objective="lambdarank", n_estimators=200, learning_rate=0.05, num_leaves=15,
        min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=1.0,
        random_state=seed, n_jobs=4, verbose=-1, importance_type="gain",
    )
    groups = [len(pool.pool) for pool in trainable]
    return model.fit(stack_features(trainable), stack_labels(trainable), group=groups)


def read_logistic_coefficients(model: LogisticRegression) -> dict[str, float]:
    names = FEATURE_NAMES + MISSING_NAMES
    return dict(zip(names, model.coef_[0].tolist()))


def read_boosted_importances(model: lgb.LGBMRanker) -> dict[str, float]:
    gains = model.feature_importances_.astype(float)
    return dict(zip(FEATURE_NAMES, (gains / gains.sum()).tolist()))
