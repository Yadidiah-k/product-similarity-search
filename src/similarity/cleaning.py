from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from similarity.config import Settings, get_settings
from similarity.text import (
    collapse_spaces,
    lowercase,
    none_if_empty,
    remove_apostrophes,
    remove_commas,
    remove_non_alphanumeric,
    replace_punctuation_with_spaces,
    split_camel_case,
    unify_characters,
)

CLEAN_COLUMNS = [
    "product_id", "name", "name_match_key", "brand", "brand_match_key", "color", "price", "weight_g",
    "browsenode", "rating", "rating_count", "rating_adjusted", "child_category", "image_url", "text",
]

COLOR_WORDS = sorted(
    [
        "black", "white", "red", "blue", "green", "yellow", "pink", "purple",
        "orange", "brown", "grey", "gray", "beige", "maroon", "navy", "navy blue",
        "sky blue", "royal blue", "dark blue", "light blue", "olive", "khaki",
        "cream", "gold", "golden", "silver", "peach", "magenta", "violet",
        "turquoise", "teal", "mustard", "wine", "coral", "lavender", "off white",
        "multicolor", "multicolour", "multi-color", "multi-colour", "charcoal",
        "rust", "mint", "rani", "sea green", "dark green", "light green",
    ],
    key=len,
    reverse=True,
)
COLOR_REGEX = re.compile(r"\b(" + "|".join(re.escape(color) for color in COLOR_WORDS) + r")\b")
COLOR_SPELLINGS = {
    "gray": "grey", "golden": "gold", "multicolour": "multicolor",
    "multi-color": "multicolor", "multi-colour": "multicolor",
}

WEIGHT_REGEX = re.compile(r"^\s*([\d.,]+)\s*(g|grams?|kg|kilograms?)\s*$", re.IGNORECASE)
WRITTEN_REVIEWS_REGEX = re.compile(r"([\d,]+)\s+customer reviews?", re.IGNORECASE)


def load_raw_products(path: Path | None = None) -> pd.DataFrame:
    path = Path(path or get_settings().data_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}. Unzip archive.zip into data/ or set SIM_DATA_PATH.")
    return pd.read_json(path, lines=True, dtype=False)


def keep_most_complete_row_per_asin(raw: pd.DataFrame) -> pd.DataFrame:
    ranked = raw.assign(filled_cells=raw.notna().sum(axis=1))
    ranked = ranked.sort_values(["filled_cells", "crawl_timestamp"], ascending=False, kind="stable")
    is_repeat = ranked["asin"].duplicated() & ranked["asin"].notna()
    return ranked[~is_repeat].sort_index().drop(columns="filled_cells").reset_index(drop=True)


def name_match_key(name: object) -> str | None:
    if not isinstance(name, str):
        return None
    text = remove_apostrophes(lowercase(unify_characters(name)))
    return none_if_empty(collapse_spaces(replace_punctuation_with_spaces(text)))


def normalize_brand(raw_brand: object, settings: Settings) -> str | None:
    if not isinstance(raw_brand, str):
        return None
    brand = collapse_spaces(lowercase(raw_brand))
    if not brand or brand in settings.uninformative_brands:
        return None
    return brand


def brand_match_key(brand: object) -> str | None:
    if not isinstance(brand, str):
        return None
    return none_if_empty(remove_non_alphanumeric(lowercase(unify_characters(brand))))


def color_from_name(name: object) -> str | None:
    if not isinstance(name, str):
        return None
    match = COLOR_REGEX.search(lowercase(name))
    if not match:
        return None
    return COLOR_SPELLINGS.get(match.group(1), match.group(1))


def parse_price(raw_price: object) -> float:
    try:
        price = float(remove_commas(str(raw_price)))
    except (TypeError, ValueError):
        return np.nan
    return price if price > 0 else np.nan


def parse_weight_grams(raw_weight: object, settings: Settings) -> float:
    if raw_weight is None or str(raw_weight).strip() == settings.weight_sentinel:
        return np.nan
    match = WEIGHT_REGEX.match(str(raw_weight))
    if not match:
        return np.nan
    grams = float(remove_commas(match.group(1)))
    if lowercase(match.group(2)).startswith("k"):
        grams *= 1000
    if any(abs(grams - placeholder) < 1e-6 for placeholder in settings.weight_placeholder_values_g):
        return np.nan
    return grams if settings.weight_min_g <= grams <= settings.weight_max_g else np.nan


def count_written_reviews(product_details: object) -> int:
    if not isinstance(product_details, dict):
        return 0
    match = WRITTEN_REVIEWS_REGEX.search(str(product_details.get("Customer_Reviews", "")))
    return int(remove_commas(match.group(1))) if match else 0


def count_ratings(product_details: object, total_ratings: object) -> int:
    written_reviews = count_written_reviews(product_details)
    total = pd.to_numeric(remove_commas(str(total_ratings)), errors="coerce")
    return written_reviews if pd.isna(total) else max(written_reviews, int(total))


def shrink_rating_toward_mean(rating: pd.Series, rating_count: pd.Series, prior_strength: float) -> pd.Series:
    mean_of_rated = rating[rating_count > 0].mean()
    count = rating_count.astype(float)
    return (prior_strength * mean_of_rated + count * rating) / (prior_strength + count)


def child_category_from_sales_rank(sales_rank: object) -> str | None:
    if isinstance(sales_rank, dict) and sales_rank:
        return next(iter(sales_rank))
    return None


def first_image_url(urls: object) -> str | None:
    if isinstance(urls, str) and urls.strip():
        return urls.split("|")[0].strip()
    return None


def build_embedding_text(name: pd.Series, brand: pd.Series, child_category: pd.Series) -> pd.Series:
    category_words = child_category.fillna("").map(split_camel_case)
    return (name + ". " + brand.fillna("") + ". " + category_words).str.strip(" .")


def add_identity_fields(products: pd.DataFrame, raw: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    products["product_id"] = raw["uniq_id"].astype(str)
    products["name"] = raw["product_name"].fillna("").astype(str).str.strip()
    products["name_match_key"] = products["name"].map(name_match_key)
    products["brand"] = raw["brand"].map(lambda brand: normalize_brand(brand, settings))
    products["brand_match_key"] = products["brand"].map(brand_match_key)
    products["color"] = products["name"].map(color_from_name)
    return products


def add_numeric_fields(products: pd.DataFrame, raw: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    products["price"] = raw["sales_price"].map(parse_price)
    products["weight_g"] = raw["weight"].map(lambda weight: parse_weight_grams(weight, settings))
    return products


def add_rating_fields(products: pd.DataFrame, raw: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    products["rating"] = pd.to_numeric(raw["rating"], errors="coerce")
    products["rating_count"] = [
        count_ratings(details, total)
        for details, total in zip(raw["product_details__k_v_pairs"], raw["no__of_reviews"])
    ]
    products["rating_adjusted"] = shrink_rating_toward_mean(
        products["rating"], products["rating_count"], settings.rating_prior_strength
    )
    return products


def add_category_fields(products: pd.DataFrame, raw: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    products["browsenode"] = raw["browsenode"].astype("string")
    products["child_category"] = raw["sales_rank_in_child_category"].map(child_category_from_sales_rank)
    products["image_url"] = raw["medium"].map(first_image_url)
    products["text"] = build_embedding_text(products["name"], products["brand"], products["child_category"])
    return products


def clean_products(raw: pd.DataFrame, settings: Settings | None = None) -> pd.DataFrame:
    settings = settings or get_settings()
    raw = keep_most_complete_row_per_asin(raw)
    products = pd.DataFrame(index=raw.index)
    for add_fields in (add_identity_fields, add_numeric_fields, add_rating_fields, add_category_fields):
        products = add_fields(products, raw, settings)
    products = products.drop_duplicates("product_id").reset_index(drop=True)
    return products[CLEAN_COLUMNS]
