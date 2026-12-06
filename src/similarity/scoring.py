import numpy as np
import pandas as pd

from similarity.config import Settings, get_settings


FEATURE_NAMES = ["text", "image", "category", "brand", "color", "fabric", "price", "weight"]


def compute_image_similarity(
    query_vector: np.ndarray, candidate_vectors: np.ndarray, query_valid: bool, candidate_valid: np.ndarray
) -> np.ndarray:
    if not query_valid:
        return np.full(len(candidate_vectors), np.nan)
    similarity = candidate_vectors @ query_vector
    return np.where(candidate_valid, similarity, np.nan)


def compute_exact_match(query_value: object, candidate_values: pd.Series) -> pd.Series:
    if pd.isna(query_value):
        return pd.Series(np.nan, index=candidate_values.index)
    match = (candidate_values == query_value).astype(float)
    return match.where(candidate_values.notna())


def compute_log_ratio_similarity(query_value: float, candidate_values: pd.Series, tau: float) -> pd.Series:
    if pd.isna(query_value):
        return pd.Series(np.nan, index=candidate_values.index)
    gap = (np.log(candidate_values.astype(float)) - np.log(query_value)).abs()
    return np.exp(-gap / tau)


def compute_price_similarity(query_price: float, candidate_prices: pd.Series, tau: float) -> pd.Series:
    return compute_log_ratio_similarity(query_price, candidate_prices, tau)


def compute_weight_similarity(query_weight_g: float, candidate_weights_g: pd.Series, tau: float) -> pd.Series:
    return compute_log_ratio_similarity(query_weight_g, candidate_weights_g, tau)


def compute_color_match(
    query_color: object,
    query_family: object,
    candidate_colors: pd.Series,
    candidate_families: pd.Series,
    family_score: float,
) -> pd.Series:
    exact = compute_exact_match(query_color, candidate_colors)
    family = compute_exact_match(query_family, candidate_families).fillna(0.0)
    differs = exact == 0
    return exact.where(~differs, family * family_score)


def compute_category_match(
    query_browsenode: object,
    query_child_category: object,
    candidate_browsenodes: pd.Series,
    candidate_child_categories: pd.Series,
    child_score: float,
) -> pd.Series:
    same_node = compute_exact_match(query_browsenode, candidate_browsenodes)
    same_child = compute_exact_match(query_child_category, candidate_child_categories)
    comparable = same_node.notna() | same_child.notna()
    score = pd.Series(np.nan, index=candidate_browsenodes.index)
    score[comparable] = 0.0
    score[same_child == 1.0] = child_score
    score[same_node == 1.0] = 1.0
    return score


def shrink_toward_pool_mean(scores: pd.Series, reliability: pd.Series) -> pd.Series:
    prior = scores.mean()
    if pd.isna(prior):
        return scores
    return reliability * scores + (1 - reliability) * prior


def fill_missing_with_pool_mean(feature_scores: pd.DataFrame) -> pd.DataFrame:
    return feature_scores.fillna(feature_scores.mean())


def compute_text_only_similarity(feature_scores: pd.DataFrame) -> pd.Series:
    return feature_scores["text"]


def compute_feature_contributions(scored_features: pd.DataFrame, feature_weights: dict[str, float]) -> pd.DataFrame:
    weights = pd.Series(feature_weights)[scored_features.columns]
    available = scored_features.notna()
    weight_total = available.mul(weights, axis=1).sum(axis=1)
    contributions = scored_features.mul(weights, axis=1).div(weight_total, axis=0)
    return contributions.add_prefix("contribution_")


def compute_pair_label_reliability(query_reliability: float, candidate_reliability: pd.Series) -> pd.Series:
    return candidate_reliability * query_reliability


def build_feature_weights(settings: Settings) -> dict[str, float]:
    return {
        "text": settings.feature_weight_text,
        "image": settings.feature_weight_image,
        "category": settings.feature_weight_category,
        "brand": settings.feature_weight_brand,
        "color": settings.feature_weight_color,
        "fabric": settings.feature_weight_fabric,
        "price": settings.feature_weight_price,
        "weight": settings.feature_weight_weight,
    }


def combine_feature_scores(feature_scores: pd.DataFrame, feature_weights: dict[str, float]) -> pd.Series:
    weights = pd.Series(feature_weights)[feature_scores.columns]
    available = feature_scores.notna()
    weighted_sum = feature_scores.fillna(0.0).mul(weights, axis=1).sum(axis=1)
    weight_total = available.mul(weights, axis=1).sum(axis=1)
    return (weighted_sum / weight_total).where(weight_total > 0)


def compute_neutral_rating(products: pd.DataFrame) -> float:
    reviewed = products["review_count"] > 0
    return float(products.loc[reviewed, "rating"].mean())


def apply_quality_bonus(
    similarity: pd.Series,
    adjusted_rating: pd.Series,
    neutral_rating: float,
    strength: float,
) -> pd.Series:
    return similarity + strength * (adjusted_rating - neutral_rating)


def score_candidates(
    products: pd.DataFrame,
    query_position: int,
    candidate_positions: np.ndarray,
    text_similarity: np.ndarray,
    settings: Settings | None = None,
    image_similarity: np.ndarray | None = None,
) -> pd.DataFrame:
    settings = settings or get_settings()
    query = products.iloc[query_position]
    candidates = products.iloc[candidate_positions]

    feature_scores = pd.DataFrame(
        {
            "text": pd.Series(text_similarity, index=candidates.index),
            "image": pd.Series(
                image_similarity if image_similarity is not None and settings.use_image_feature else np.nan,
                index=candidates.index,
                dtype=float,
            ),
            "category": compute_category_match(
                query["browsenode_filled"], query["child_category"],
                candidates["browsenode_filled"], candidates["child_category"],
                settings.category_child_score,
            ),
            "brand": compute_exact_match(query["brand_key"], candidates["brand_key"]),
            "color": compute_color_match(
                query["color"], query["color_family"],
                candidates["color"], candidates["color_family"],
                settings.color_family_score,
            ),
            "fabric": compute_exact_match(query["fabric"], candidates["fabric"]),
            "price": compute_price_similarity(query["price"], candidates["price"], settings.price_tau),
            "weight": compute_weight_similarity(query["weight_g"], candidates["weight_g"], settings.weight_tau),
        }
    )

    if settings.use_label_reliability and "label_reliability" in products.columns:
        pair_reliability = compute_pair_label_reliability(query["label_reliability"], candidates["label_reliability"])
        feature_scores["category"] = shrink_toward_pool_mean(feature_scores["category"], pair_reliability)

    if settings.scoring_mode == "text_only":
        scored_features = feature_scores[["text"]]
        feature_weights = {"text": 1.0}
    else:
        scored_features = (
            fill_missing_with_pool_mean(feature_scores)
            if settings.missing_value_strategy == "pool_mean"
            else feature_scores
        )
        feature_weights = build_feature_weights(settings)
    similarity = combine_feature_scores(scored_features, feature_weights)
    contributions = compute_feature_contributions(scored_features, feature_weights)
    quality_bonus = settings.quality_bonus_strength * (candidates["rating_adjusted"] - compute_neutral_rating(products))
    result = pd.concat(
        [
            feature_scores,
            contributions,
            pd.DataFrame({"similarity": similarity, "quality_bonus": quality_bonus, "final_score": similarity + quality_bonus}),
        ],
        axis=1,
    )
    return result.sort_values("final_score", ascending=False)
