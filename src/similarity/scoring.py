from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from similarity.config import Settings

MATCHED_ATTRIBUTES = ["browsenode", "child_category", "brand_match_key", "color", "color_family", "fabric", "gender_age"]
CLOSENESS_ATTRIBUTES = ["price", "weight_g"]
ALL_ATTRIBUTES = MATCHED_ATTRIBUTES + CLOSENESS_ATTRIBUTES


def load_importance_multipliers(settings: Settings) -> dict[str, float]:
    path = settings.attribute_importance_path
    if not path.exists():
        raise FileNotFoundError(f"No attribute importance at {path}. Run experiments/attribute_importance/train_attribute_importance.py.")
    learned = json.loads(path.read_text(encoding="utf-8"))["importance"]
    strength = settings.importance_strength
    return {attribute: (1 - strength) + strength * learned[attribute] for attribute in ALL_ATTRIBUTES}


@dataclass
class AttributeWeights:
    information_by_attribute: dict[str, pd.Series]
    closeness_weight: float
    multiplier_by_attribute: dict[str, float] = field(default_factory=lambda: dict.fromkeys(ALL_ATTRIBUTES, 1.0))

    @classmethod
    def from_products(cls, products: pd.DataFrame, multipliers: dict[str, float] | None = None) -> AttributeWeights:
        information = {
            attribute: -np.log(products[attribute].value_counts(normalize=True))
            for attribute in MATCHED_ATTRIBUTES
        }
        all_values = np.concatenate([values.to_numpy() for values in information.values()])
        weights = cls(information_by_attribute=information, closeness_weight=float(np.median(all_values)))
        if multipliers is not None:
            weights.multiplier_by_attribute = multipliers
        return weights

    def information_of(self, attribute: str, value: object) -> float:
        return float(self.information_by_attribute[attribute].get(value, 0.0))


def log_closeness(query_value: float, candidate_values: pd.Series, zero_at_ratio: float) -> pd.Series:
    gap = (np.log(candidate_values.astype(float)) - np.log(query_value)).abs()
    return (1 - gap / np.log(zero_at_ratio)).clip(lower=0)


def rarity_points(query: pd.Series, candidates: pd.DataFrame, weights: AttributeWeights, settings: Settings) -> tuple[pd.DataFrame, pd.DataFrame]:
    earned = pd.DataFrame(0.0, index=candidates.index, columns=ALL_ATTRIBUTES)
    possible = pd.DataFrame(0.0, index=candidates.index, columns=ALL_ATTRIBUTES)
    for attribute in MATCHED_ATTRIBUTES:
        if pd.isna(query[attribute]):
            continue
        points = weights.information_of(attribute, query[attribute])
        both_known = candidates[attribute].notna()
        possible[attribute] = both_known * points
        earned[attribute] = (both_known & (candidates[attribute] == query[attribute])) * points
    for attribute in CLOSENESS_ATTRIBUTES:
        if pd.isna(query[attribute]):
            continue
        both_known = candidates[attribute].notna()
        closeness = log_closeness(query[attribute], candidates[attribute], settings.closeness_zero_at_ratio).fillna(0.0)
        possible[attribute] = both_known * weights.closeness_weight
        earned[attribute] = both_known * closeness * weights.closeness_weight
    return earned, possible


def image_similarity(query_vector: np.ndarray, candidate_vectors: np.ndarray, query_has_photo: bool, candidates_have_photo: np.ndarray) -> np.ndarray:
    if not query_has_photo:
        return np.full(len(candidate_vectors), np.nan)
    return np.where(candidates_have_photo, candidate_vectors @ query_vector, np.nan)
