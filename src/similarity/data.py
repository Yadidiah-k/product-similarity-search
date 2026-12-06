"""Load the raw Amazon Fashion dump and turn it into one clean table.

Design rule: cleaning never invents values. Anything unknown becomes
NaN / None, and later stages decide how to handle missing features.
That is what makes the "fallback when a feature is missing" possible.

Data problems this module handles (found by exploring the 30k rows):
  * weight: 79% of rows hold the placeholder 999999999; the rest are
    strings in mixed units ("249 g", "1.2 Kilograms").
  * sales_price: a string, missing for about 10% of rows.
  * color: no column exists, so it is extracted from the product name.
  * brand: missing for about 27%; "Generic" etc. carry no signal.
  * rating: some ratings rest on 1-3 reviews, so a raw 5.0 is noisy.
    The review count is parsed out and the rating is shrunk toward the
    dataset mean (Bayesian average).
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from similarity.config import Settings, get_settings
from similarity.duplicates import drop_exact_duplicates
from similarity.normalize import IDENTIFIER_KEY, TEXT_KEY, add_keys

# Columns of the final clean table, in order.
CLEAN_COLUMNS = [
    "product_id", "name", "name_key", "brand", "brand_key", "color", "price", "weight_g", "browsenode",
    "rating", "review_count", "rating_adjusted",
    "parent_category", "child_category", "image_url", "text",
]

# Longest names first, so "navy blue" wins over "blue".
_COLORS = sorted(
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
_COLOR_RE = re.compile(r"\b(" + "|".join(re.escape(c) for c in _COLORS) + r")\b")
# Collapse spelling variants into one canonical value.
_COLOR_ALIASES = {
    "gray": "grey", "golden": "gold", "multicolour": "multicolor",
    "multi-color": "multicolor", "multi-colour": "multicolor",
}

_WEIGHT_RE = re.compile(r"^\s*([\d.,]+)\s*(g|grams?|kg|kilograms?)\s*$", re.IGNORECASE)
_REVIEWS_RE = re.compile(r"([\d,]+)\s+customer reviews?", re.IGNORECASE)


# ---------- field parsers (small, pure, unit-tested) ----------

def parse_weight_grams(raw: object, settings: Settings | None = None) -> float:
    """'249 g' -> 249.0, '1.2 Kilograms' -> 1200.0, sentinel/junk -> NaN."""
    s = settings or get_settings()
    if raw is None or str(raw).strip() == s.weight_sentinel:
        return np.nan
    m = _WEIGHT_RE.match(str(raw))
    if not m:
        return np.nan
    value = float(m.group(1).replace(",", ""))
    if m.group(2).lower().startswith("k"):
        value *= 1000
    if any(abs(value - placeholder) < 1e-6 for placeholder in s.weight_placeholder_values_g):
        return np.nan
    return value if s.weight_min_g <= value <= s.weight_max_g else np.nan


def parse_price(raw: object) -> float:
    """'1,299.00' -> 1299.0; missing or non-positive -> NaN."""
    try:
        value = float(str(raw).replace(",", ""))
    except (TypeError, ValueError):
        return np.nan
    return value if value > 0 else np.nan


def parse_review_count(details: object) -> int:
    """Pull '23' out of '3.7 out of 5 stars 23 customer reviews'."""
    if not isinstance(details, dict):
        return 0
    m = _REVIEWS_RE.search(str(details.get("Customer_Reviews", "")))
    return int(m.group(1).replace(",", "")) if m else 0


def extract_color(text: object) -> str | None:
    """First known color word in the text, canonicalised; None if absent."""
    if not isinstance(text, str):
        return None
    m = _COLOR_RE.search(text.lower())
    if not m:
        return None
    return _COLOR_ALIASES.get(m.group(1), m.group(1))


def normalize_brand(raw: object, settings: Settings | None = None) -> str | None:
    """Lower-case and trim; uninformative brands become None."""
    s = settings or get_settings()
    if not isinstance(raw, str) or not raw.strip():
        return None
    brand = " ".join(raw.lower().split())
    return None if brand in s.uninformative_brands else brand


def first_category(rank: object) -> str | None:
    """{'WomensKurtasKurtis': '#1793'} -> 'WomensKurtasKurtis'."""
    if isinstance(rank, dict) and rank:
        return next(iter(rank))
    return None


def first_image(urls: object) -> str | None:
    """Image fields are '|'-separated URL lists; keep the first."""
    if isinstance(urls, str) and urls.strip():
        return urls.split("|")[0].strip()
    return None


def bayesian_rating(rating: pd.Series, reviews: pd.Series, prior_strength: float) -> pd.Series:
    """Shrink each rating toward the global mean in proportion to how few
    reviews it has: (C*mean + n*r) / (C + n).

    A 5.0 from 1 review ends up near the mean; a 4.6 from 500 reviews
    stays at about 4.6.
    """
    mean = rating[reviews > 0].mean()
    n = reviews.astype(float)
    return (prior_strength * mean + n * rating) / (prior_strength + n)


# ---------- table-level functions ----------

def load_raw(path: Path | None = None) -> pd.DataFrame:
    """Read the line-delimited JSON file (one product per line)."""
    path = path or get_settings().data_path
    if not Path(path).exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Unzip data/archive.zip into data/ "
            "or set SIM_DATA_PATH."
        )
    return pd.read_json(path, lines=True, dtype=False)


def clean(raw: pd.DataFrame, settings: Settings | None = None) -> pd.DataFrame:
    """Raw dump -> one tidy row per product with typed columns."""
    s = settings or get_settings()
    df = pd.DataFrame()
    df["product_id"] = raw["uniq_id"].astype(str)
    df["name"] = raw["product_name"].fillna("").astype(str).str.strip()
    df["brand"] = raw["brand"].map(lambda b: normalize_brand(b, s))
    df["color"] = df["name"].map(extract_color)
    df["price"] = raw["sales_price"].map(parse_price)
    df["weight_g"] = raw["weight"].map(lambda w: parse_weight_grams(w, s))

    df["rating"] = pd.to_numeric(raw["rating"], errors="coerce")
    df["review_count"] = raw["product_details__k_v_pairs"].map(parse_review_count)
    df["rating_adjusted"] = bayesian_rating(df["rating"], df["review_count"], s.rating_prior_strength)

    df["parent_category"] = raw["sales_rank_in_parent_category"].map(first_category)
    df["child_category"] = raw["sales_rank_in_child_category"].map(first_category)
    df["image_url"] = raw["medium"].map(first_image)
    df["browsenode"] = raw["browsenode"].astype("string")

    # One text field for the embedding model. Category is written out
    # ("WomensKurtasKurtis" -> "Womens Kurtas Kurtis") so the model can read it.
    category_text = df["child_category"].fillna("").str.replace(r"(?<!^)(?=[A-Z])", " ", regex=True)
    df["text"] = (
        df["name"] + ". " + df["brand"].fillna("") + ". " + category_text
    ).str.strip(" .")

    # Comparison keys for duplicate detection. The original columns stay as they are.
    df = add_keys(df, {"name_key": ("name", TEXT_KEY), "brand_key": ("brand", IDENTIFIER_KEY)})

    # IDs must be unique: the API looks products up by them.
    df = df.drop_duplicates("product_id").reset_index(drop=True)
    return df[CLEAN_COLUMNS]


def data_quality_report(df: pd.DataFrame) -> dict[str, float]:
    """Share of rows where each feature is present. Goes into the README."""
    cols = ["brand", "color", "price", "weight_g", "rating", "child_category", "image_url"]
    return {c: round(float(df[c].notna().mean()), 3) for c in cols} | {"rows": len(df)}


def load_clean(path: Path | None = None) -> pd.DataFrame:
    """Load, remove re-crawled listings (same ASIN), then clean.

    De-duplication runs on the raw table because choosing the best copy
    needs every original field (the most complete row wins).
    """
    raw = drop_exact_duplicates(load_raw(path), key="asin", tiebreak="crawl_timestamp")
    return clean(raw)
