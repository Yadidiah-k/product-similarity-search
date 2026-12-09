from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from similarity.config import Settings
from similarity.scoring import ALL_ATTRIBUTES, CLOSENESS_ATTRIBUTES, MATCHED_ATTRIBUTES, AttributeWeights

NOT_KNOWN = -1
ATTRIBUTE_SIMILARITY_DECIMALS = 10


@dataclass
class ScoringArrays:
    codes: dict[str, np.ndarray]
    information_per_code: dict[str, np.ndarray]
    numbers: dict[str, np.ndarray]
    multipliers: np.ndarray
    closeness_weight: float
    rating_adjusted: np.ndarray
    duplicate_group: np.ndarray
    gender_age: np.ndarray

    @classmethod
    def from_products(cls, products: pd.DataFrame, weights: AttributeWeights) -> ScoringArrays:
        codes, information_per_code = {}, {}
        for attribute in MATCHED_ATTRIBUTES:
            attribute_codes, distinct_values = pd.factorize(products[attribute])
            codes[attribute] = attribute_codes.astype(np.int32)
            information_per_code[attribute] = weights.information_by_attribute[attribute].reindex(distinct_values).fillna(0.0).to_numpy()
        return cls(
            codes=codes,
            information_per_code=information_per_code,
            numbers={attribute: products[attribute].to_numpy(dtype=float, na_value=np.nan) for attribute in CLOSENESS_ATTRIBUTES},
            multipliers=np.array([weights.multiplier_by_attribute[attribute] for attribute in ALL_ATTRIBUTES]),
            closeness_weight=weights.closeness_weight,
            rating_adjusted=products["rating_adjusted"].to_numpy(dtype=float, na_value=np.nan),
            duplicate_group=products["duplicate_group"].to_numpy(),
            gender_age=products["gender_age"].to_numpy(dtype=object),
        )


def compute_log_closeness(query_value: float, candidate_values: np.ndarray, zero_at_ratio: float) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        gap = np.abs(np.log(candidate_values) - np.log(query_value))
        closeness = np.maximum(1 - gap / np.log(zero_at_ratio), 0)
    return np.where(np.isnan(closeness), 0.0, closeness)


def compute_attribute_similarity(arrays: ScoringArrays, query_row: int, rows: np.ndarray, settings: Settings) -> np.ndarray:
    earned = np.zeros((len(ALL_ATTRIBUTES), len(rows)))
    possible = np.zeros_like(earned)
    for column, attribute in enumerate(MATCHED_ATTRIBUTES):
        query_code = arrays.codes[attribute][query_row]
        if query_code == NOT_KNOWN:
            continue
        points = arrays.information_per_code[attribute][query_code]
        candidate_codes = arrays.codes[attribute][rows]
        both_known = candidate_codes != NOT_KNOWN
        possible[column] = both_known * points
        earned[column] = (both_known & (candidate_codes == query_code)) * points
    for column, attribute in enumerate(CLOSENESS_ATTRIBUTES, start=len(MATCHED_ATTRIBUTES)):
        query_value = arrays.numbers[attribute][query_row]
        if np.isnan(query_value):
            continue
        candidate_values = arrays.numbers[attribute][rows]
        both_known = ~np.isnan(candidate_values)
        closeness = compute_log_closeness(query_value, candidate_values, settings.closeness_zero_at_ratio)
        possible[column] = both_known * arrays.closeness_weight
        earned[column] = both_known * closeness * arrays.closeness_weight
    attribute_multipliers = arrays.multipliers[:, None]
    earned_total = (earned * attribute_multipliers).sum(axis=0)
    possible_total = (possible * attribute_multipliers).sum(axis=0)
    similarity = np.where(possible_total > 0, earned_total / np.where(possible_total > 0, possible_total, 1.0), np.nan)
    return np.round(similarity, ATTRIBUTE_SIMILARITY_DECIMALS)


def rank_with_unknown_in_the_middle(values: np.ndarray) -> np.ndarray:
    ranks = np.full(len(values), (len(values) + 1) / 2)
    known = ~np.isnan(values)
    if known.any():
        _, group_of_value, group_sizes = np.unique(-values[known], return_inverse=True, return_counts=True)
        last_rank = np.cumsum(group_sizes)
        first_rank = last_rank - group_sizes + 1
        ranks[known] = ((first_rank + last_rank) / 2)[group_of_value]
    return ranks


def fuse_ranks(signals: dict[str, np.ndarray], ranks: dict[str, np.ndarray], k: int, weights: dict[str, float] | None = None) -> np.ndarray:
    fused = np.zeros(len(next(iter(signals.values()))))
    for name, values in signals.items():
        if not np.isnan(values).all():
            fused += (weights or {}).get(name, 1.0) / (k + ranks[name])
    return fused


def fusion_weights(settings: Settings) -> dict[str, float]:
    return {"text": settings.fusion_weight_text, "image": settings.fusion_weight_image, "attributes": settings.fusion_weight_attributes}


def score_candidates_fast(
    arrays: ScoringArrays, query_row: int, rows: np.ndarray, text_similarity: np.ndarray, image_scores: np.ndarray | None, settings: Settings
) -> pd.DataFrame:
    signals = {
        "text": text_similarity,
        "image": image_scores if image_scores is not None and settings.use_image_feature else np.full(len(rows), np.nan),
        "attributes": compute_attribute_similarity(arrays, query_row, rows, settings),
    }
    ranks = {name: rank_with_unknown_in_the_middle(values) for name, values in signals.items()}
    scored = pd.DataFrame(
        {
            **signals,
            **{f"{name}_rank": values for name, values in ranks.items()},
            "fused_score": fuse_ranks(signals, ranks, settings.rank_fusion_k, fusion_weights(settings)),
            "rating_adjusted": arrays.rating_adjusted[rows],
        },
        index=rows,
    )
    return scored.sort_values(["fused_score", "rating_adjusted"], ascending=False, kind="stable")


def keep_one_per_duplicate_group(scored: pd.DataFrame, arrays: ScoringArrays) -> pd.DataFrame:
    groups = arrays.duplicate_group[scored.index.to_numpy()]
    _, first_positions = np.unique(groups, return_index=True)
    keep = np.zeros(len(scored), dtype=bool)
    keep[first_positions] = True
    return scored[keep]


def compute_gender_age_mask(query_group: object, candidate_groups: np.ndarray, fits_everyone: str, compatible: dict[str, set[str]]) -> np.ndarray:
    if pd.isna(query_group) or query_group == fits_everyone:
        return np.ones(len(candidate_groups), dtype=bool)
    allowed = compatible.get(query_group, {query_group})
    return np.fromiter((pd.isna(group) or group == fits_everyone or group in allowed for group in candidate_groups), dtype=bool, count=len(candidate_groups))
