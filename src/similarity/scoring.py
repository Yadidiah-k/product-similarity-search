from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from similarity.config import Settings, get_settings

MATCHED_ATTRIBUTES = ["browsenode", "child_category", "brand_match_key", "color", "color_family", "fabric"]
CLOSENESS_ATTRIBUTES = ["price", "weight_g"]


@dataclass
class RarityWeights:
    information_by_attribute: dict[str, pd.Series]
    closeness_weight: float

    @classmethod
    def from_products(cls, products: pd.DataFrame) -> RarityWeights:
        information = {
            attribute: -np.log(products[attribute].value_counts(normalize=True))
            for attribute in MATCHED_ATTRIBUTES
        }
        all_values = np.concatenate([values.to_numpy() for values in information.values()])
        return cls(information_by_attribute=information, closeness_weight=float(np.median(all_values)))

    def information_of(self, attribute: str, value: object) -> float:
        return float(self.information_by_attribute[attribute].get(value, 0.0))


def log_closeness(query_value: float, candidate_values: pd.Series, zero_at_ratio: float) -> pd.Series:
    gap = (np.log(candidate_values.astype(float)) - np.log(query_value)).abs()
    return (1 - gap / np.log(zero_at_ratio)).clip(lower=0)


def attribute_similarity(query: pd.Series, candidates: pd.DataFrame, rarity: RarityWeights, settings: Settings) -> pd.Series:
    earned = pd.Series(0.0, index=candidates.index)
    possible = pd.Series(0.0, index=candidates.index)
    for attribute in MATCHED_ATTRIBUTES:
        if pd.isna(query[attribute]):
            continue
        points = rarity.information_of(attribute, query[attribute])
        both_known = candidates[attribute].notna()
        possible += both_known * points
        earned += (both_known & (candidates[attribute] == query[attribute])) * points
    for attribute in CLOSENESS_ATTRIBUTES:
        if pd.isna(query[attribute]):
            continue
        both_known = candidates[attribute].notna()
        closeness = log_closeness(query[attribute], candidates[attribute], settings.closeness_zero_at_ratio).fillna(0.0)
        possible += both_known * rarity.closeness_weight
        earned += both_known * closeness * rarity.closeness_weight
    return (earned / possible).where(possible > 0)


def image_similarity(query_vector: np.ndarray, candidate_vectors: np.ndarray, query_has_photo: bool, candidates_have_photo: np.ndarray) -> np.ndarray:
    if not query_has_photo:
        return np.full(len(candidate_vectors), np.nan)
    return np.where(candidates_have_photo, candidate_vectors @ query_vector, np.nan)


def rank_with_unknown_in_the_middle(values: pd.Series) -> pd.Series:
    ranks = values.rank(ascending=False, method="average")
    middle_rank = (len(values) + 1) / 2
    return ranks.fillna(middle_rank)


def reciprocal_rank_fusion(signals: pd.DataFrame, k: int) -> pd.Series:
    fused = pd.Series(0.0, index=signals.index)
    for signal in signals.columns:
        if signals[signal].notna().any():
            fused += 1 / (k + rank_with_unknown_in_the_middle(signals[signal]))
    return fused


def score_candidates(
    products: pd.DataFrame,
    query_row: int,
    candidate_rows: np.ndarray,
    text_similarity: np.ndarray,
    image_scores: np.ndarray | None,
    rarity: RarityWeights,
    settings: Settings | None = None,
) -> pd.DataFrame:
    settings = settings or get_settings()
    query = products.iloc[query_row]
    candidates = products.iloc[candidate_rows]
    signals = pd.DataFrame(
        {
            "text": text_similarity,
            "image": image_scores if image_scores is not None and settings.use_image_feature else np.nan,
            "attributes": attribute_similarity(query, candidates, rarity, settings).to_numpy(),
        },
        index=candidates.index,
    )
    ranks = signals.apply(rank_with_unknown_in_the_middle).add_suffix("_rank")
    scored = pd.concat([signals, ranks], axis=1).assign(
        fused_score=reciprocal_rank_fusion(signals, settings.rank_fusion_k),
        rating_adjusted=candidates["rating_adjusted"],
    )
    return scored.sort_values(["fused_score", "rating_adjusted"], ascending=False, kind="stable")
