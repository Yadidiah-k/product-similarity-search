import numpy as np
import pandas as pd

from similarity.config import Settings, get_settings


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


def compute_pair_label_reliability(query_reliability: float, candidate_reliability: pd.Series) -> pd.Series:
    return candidate_reliability * query_reliability


def build_feature_weights(settings: Settings) -> dict[str, float]:
    return {
        "text": settings.feature_weight_text,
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
) -> pd.DataFrame:
    settings = settings or get_settings()
    query = products.iloc[query_position]
    candidates = products.iloc[candidate_positions]

    feature_scores = pd.DataFrame(
        {
            "text": pd.Series(text_similarity, index=candidates.index),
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

    similarity = combine_feature_scores(feature_scores, build_feature_weights(settings))
    final_score = apply_quality_bonus(
        similarity,
        candidates["rating_adjusted"],
        compute_neutral_rating(products),
        settings.quality_bonus_strength,
    )
    result = feature_scores.assign(similarity=similarity, final_score=final_score)
    return result.sort_values("final_score", ascending=False)
