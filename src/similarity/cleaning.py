from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from similarity.config import Settings, get_settings

CLEAN_COLUMNS = [
    "product_id", "name", "name_key", "brand", "brand_key", "color", "price", "weight_g", "browsenode",
    "rating", "review_count", "rating_adjusted", "child_category", "image_url", "text",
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
COLOR_ALIASES = {
    "gray": "grey", "golden": "gold", "multicolour": "multicolor",
    "multi-color": "multicolor", "multi-colour": "multicolor",
}

WEIGHT_REGEX = re.compile(r"^\s*([\d.,]+)\s*(g|grams?|kg|kilograms?)\s*$", re.IGNORECASE)
REVIEW_COUNT_REGEX = re.compile(r"([\d,]+)\s+customer reviews?", re.IGNORECASE)
APOSTROPHE_REGEX = re.compile(r"['’‘`´]")
NON_WORD_REGEX = re.compile(r"[\W_]+")
SPACES_REGEX = re.compile(r"\s+")
CAMEL_CASE_BOUNDARY_REGEX = re.compile(r"(?<!^)(?=[A-Z])")


def load_raw(path: Path | None = None) -> pd.DataFrame:
    path = Path(path or get_settings().data_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}. Unzip archive.zip into data/ or set SIM_DATA_PATH.")
    return pd.read_json(path, lines=True, dtype=False)


def drop_duplicate_asins(raw: pd.DataFrame) -> pd.DataFrame:
    ranked = raw.assign(filled_cells=raw.notna().sum(axis=1))
    ranked = ranked.sort_values(["filled_cells", "crawl_timestamp"], ascending=False, kind="stable")
    is_repeat = ranked["asin"].duplicated() & ranked["asin"].notna()
    return ranked[~is_repeat].sort_index().drop(columns="filled_cells").reset_index(drop=True)


def parse_price(raw: object) -> float:
    try:
        value = float(str(raw).replace(",", ""))
    except (TypeError, ValueError):
        return np.nan
    return value if value > 0 else np.nan


def parse_weight_grams(raw: object, settings: Settings) -> float:
    if raw is None or str(raw).strip() == settings.weight_sentinel:
        return np.nan
    match = WEIGHT_REGEX.match(str(raw))
    if not match:
        return np.nan
    value = float(match.group(1).replace(",", ""))
    if match.group(2).lower().startswith("k"):
        value *= 1000
    if any(abs(value - placeholder) < 1e-6 for placeholder in settings.weight_placeholder_values_g):
        return np.nan
    return value if settings.weight_min_g <= value <= settings.weight_max_g else np.nan


def parse_review_count(details: object) -> int:
    if not isinstance(details, dict):
        return 0
    match = REVIEW_COUNT_REGEX.search(str(details.get("Customer_Reviews", "")))
    return int(match.group(1).replace(",", "")) if match else 0


def normalize_brand(raw: object, settings: Settings) -> str | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    brand = " ".join(raw.lower().split())
    return None if brand in settings.uninformative_brands else brand


def make_brand_key(brand: object) -> str | None:
    if not isinstance(brand, str):
        return None
    key = NON_WORD_REGEX.sub("", unicodedata.normalize("NFKC", brand).lower())
    return key or None


def make_name_key(name: object) -> str | None:
    if not isinstance(name, str):
        return None
    text = APOSTROPHE_REGEX.sub("", unicodedata.normalize("NFKC", name).lower())
    key = SPACES_REGEX.sub(" ", NON_WORD_REGEX.sub(" ", text)).strip()
    return key or None


def extract_color(name: object) -> str | None:
    if not isinstance(name, str):
        return None
    match = COLOR_REGEX.search(name.lower())
    if not match:
        return None
    return COLOR_ALIASES.get(match.group(1), match.group(1))


def first_category(sales_rank: object) -> str | None:
    if isinstance(sales_rank, dict) and sales_rank:
        return next(iter(sales_rank))
    return None


def first_image(urls: object) -> str | None:
    if isinstance(urls, str) and urls.strip():
        return urls.split("|")[0].strip()
    return None


def bayesian_rating(rating: pd.Series, review_count: pd.Series, prior_strength: float) -> pd.Series:
    mean_of_reviewed = rating[review_count > 0].mean()
    reviews = review_count.astype(float)
    return (prior_strength * mean_of_reviewed + reviews * rating) / (prior_strength + reviews)


def build_embedding_text(name: pd.Series, brand: pd.Series, child_category: pd.Series) -> pd.Series:
    category_words = child_category.fillna("").str.replace(CAMEL_CASE_BOUNDARY_REGEX, " ", regex=True)
    return (name + ". " + brand.fillna("") + ". " + category_words).str.strip(" .")


def clean_products(raw: pd.DataFrame, settings: Settings | None = None) -> pd.DataFrame:
    settings = settings or get_settings()
    raw = drop_duplicate_asins(raw)
    products = pd.DataFrame()
    products["product_id"] = raw["uniq_id"].astype(str)
    products["name"] = raw["product_name"].fillna("").astype(str).str.strip()
    products["name_key"] = products["name"].map(make_name_key)
    products["brand"] = raw["brand"].map(lambda brand: normalize_brand(brand, settings))
    products["brand_key"] = products["brand"].map(make_brand_key)
    products["color"] = products["name"].map(extract_color)
    products["price"] = raw["sales_price"].map(parse_price)
    products["weight_g"] = raw["weight"].map(lambda weight: parse_weight_grams(weight, settings))
    products["browsenode"] = raw["browsenode"].astype("string")
    products["rating"] = pd.to_numeric(raw["rating"], errors="coerce")
    products["review_count"] = raw["product_details__k_v_pairs"].map(parse_review_count)
    products["rating_adjusted"] = bayesian_rating(products["rating"], products["review_count"], settings.rating_prior_strength)
    products["child_category"] = raw["sales_rank_in_child_category"].map(first_category)
    products["image_url"] = raw["medium"].map(first_image)
    products["text"] = build_embedding_text(products["name"], products["brand"], products["child_category"])
    products = products.drop_duplicates("product_id").reset_index(drop=True)
    return products[CLEAN_COLUMNS]
