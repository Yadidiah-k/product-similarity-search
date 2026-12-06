import math

import pandas as pd
import pytest

from similarity.data import (
    bayesian_rating,
    clean,
    extract_color,
    normalize_brand,
    parse_price,
    parse_review_count,
    parse_weight_grams,
)


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("249 g", 249.0),
        ("99.8 g", 99.8),
        ("1.2 Kilograms", 1200.0),
        ("300 Grams", 300.0),
        ("999999999", math.nan),   # dataset placeholder
        ("50000 g", math.nan),      # 50 kg shirt -> data error
        ("very light", math.nan),   # junk text
        (None, math.nan),
    ],
)
def test_parse_weight_grams(raw, expected):
    result = parse_weight_grams(raw)
    assert (math.isnan(result) and math.isnan(expected)) or result == pytest.approx(expected)


def test_parse_price():
    assert parse_price("1,299.00") == 1299.0
    assert math.isnan(parse_price(None))
    assert math.isnan(parse_price("0"))
    assert math.isnan(parse_price("abc"))


def test_parse_review_count():
    assert parse_review_count({"Customer_Reviews": "3.7 out of 5 stars 23 customer reviews"}) == 23
    assert parse_review_count({"Customer_Reviews": "4.0 out of 5 stars 1 customer review"}) == 1
    assert parse_review_count({"Customer_Reviews": "4.5 out of 5 stars 1,204 customer reviews"}) == 1204
    assert parse_review_count({}) == 0
    assert parse_review_count(None) == 0


def test_extract_color_prefers_longest_match():
    assert extract_color("Men's Navy Blue Cotton Shirt") == "navy blue"
    assert extract_color("Women Grey Kurti") == "grey"
    assert extract_color("Women Gray Kurti") == "grey"           # alias
    assert extract_color("Cotton Kurti") is None
    assert extract_color("Redmi phone cover") is None            # word boundary: not "red"


def test_normalize_brand():
    assert normalize_brand("  BIBA ") == "biba"
    assert normalize_brand("Generic") is None
    assert normalize_brand(None) is None


def test_bayesian_rating_shrinks_low_review_counts():
    ratings = pd.Series([5.0, 4.0, 3.0])
    reviews = pd.Series([1, 1000, 1000])
    adjusted = bayesian_rating(ratings, reviews, prior_strength=10)
    assert adjusted[0] < 4.5                   # 5.0 from one review gets pulled down
    assert adjusted[1] == pytest.approx(4.0, abs=0.01)  # many reviews barely move


def test_clean_end_to_end():
    raw = pd.DataFrame(
        [
            {
                "uniq_id": "a1", "product_name": "BIBA Women Red Kurta", "brand": "BIBA",
                "sales_price": "799.00", "weight": "249 g", "rating": "4.0",
                "product_details__k_v_pairs": {"Customer_Reviews": "4.0 out of 5 stars 12 customer reviews"},
                "sales_rank_in_parent_category": {"ClothingAccessories": "#1"},
                "sales_rank_in_child_category": {"WomensKurtasKurtis": "#5"},
                "medium": "http://img/1.jpg|http://img/2.jpg", "browsenode": "100",
            },
            {
                "uniq_id": "b2", "product_name": "Cotton Shorts", "brand": None,
                "sales_price": None, "weight": "999999999", "rating": "5.0",
                "product_details__k_v_pairs": None,
                "sales_rank_in_parent_category": None,
                "sales_rank_in_child_category": None,
                "medium": None, "browsenode": None,
            },
        ]
    )
    df = clean(raw)
    a, b = df.iloc[0], df.iloc[1]
    assert (a.brand, a.color, a.price, a.weight_g, a.review_count) == ("biba", "red", 799.0, 249.0, 12)
    assert a.child_category == "WomensKurtasKurtis"
    assert a.image_url == "http://img/1.jpg"
    assert "Womens Kurtas Kurtis" in a.text
    assert b.brand is None and b.color is None
    assert math.isnan(b.price) and math.isnan(b.weight_g)
