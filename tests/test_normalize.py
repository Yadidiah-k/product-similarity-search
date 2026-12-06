import pandas as pd
import pytest

from similarity.data import clean
from similarity.normalize import (
    IDENTIFIER_KEY,
    STEPS,
    TEXT_KEY,
    Normalizer,
    add_keys,
    alphanumeric_only,
    collapse_spaces,
    drop_apostrophes,
    lowercase,
    punctuation_to_space,
    strip_accents,
    unicode_nfkc,
)


@pytest.mark.parametrize(
    "step, raw, expected",
    [
        (lowercase, "Women KURTA", "women kurta"),
        (collapse_spaces, "  a \t b\n\nc  ", "a b c"),
        (drop_apostrophes, "Women's Men\u2019s Boy`s", "Womens Mens Boys"),
        (punctuation_to_space, "T-Shirt/Top_(2)", "T Shirt Top 2 "),
        (alphanumeric_only, "Aruna-Fashions & Co.", "ArunaFashionsCo"),
        (strip_accents, "caf\u00e9", "cafe"),
        (unicode_nfkc, "\uff21\uff22\uff23", "ABC"),   # full-width ABC
    ],
)
def test_each_step(step, raw, expected):
    assert step(raw) == expected


def test_every_step_is_registered_by_its_function_name():
    assert all(name == fn.__name__ for name, fn in STEPS.items())


def test_normalizer_applies_steps_in_order():
    assert Normalizer(["lowercase", "alphanumeric_only"])("Aruna-Fashions") == "arunafashions"
    # order matters: dropping apostrophes first keeps "womens" as one word
    assert Normalizer(["drop_apostrophes", "punctuation_to_space"])("Women's") == "Womens"
    assert Normalizer(["punctuation_to_space", "drop_apostrophes"])("Women's") == "Women s"


def test_normalizer_accepts_functions_and_names():
    assert Normalizer([lowercase, "collapse_spaces"])("A  B") == "a b"


def test_unknown_step_name_fails_loudly():
    with pytest.raises(ValueError, match="Unknown normalisation step"):
        Normalizer(["lowercse"])


@pytest.mark.parametrize("value", [None, float("nan"), 5, "", "   ", "---"])
def test_blank_or_non_text_becomes_none(value):
    assert TEXT_KEY(value) is None
    assert IDENTIFIER_KEY(value) is None


def test_text_key_merges_formatting_variants_but_keeps_digits():
    a = TEXT_KEY("Max Boy's Regular Fit  T-Shirt")
    b = TEXT_KEY("max boy\u2019s regular fit t-shirt")
    assert a == b == "max boys regular fit t shirt"
    assert TEXT_KEY("Shirt (Pack of 2)") != TEXT_KEY("Shirt (Pack of 3)")
    assert TEXT_KEY("Women Kurta") != TEXT_KEY("Men Kurta")


def test_identifier_key_merges_spacing_and_punctuation():
    assert IDENTIFIER_KEY("aruna fashions") == IDENTIFIER_KEY("Aruna-Fashions") == "arunafashions"


def test_add_keys_returns_copy_and_leaves_sources_alone():
    df = pd.DataFrame({"title": ["A-B", None]})
    out = add_keys(df, {"title_key": ("title", TEXT_KEY)})
    assert list(df.columns) == ["title"]                      # input not modified
    assert out["title"].tolist() == ["A-B", None]             # original kept
    assert out["title_key"].tolist() == ["a b", None]


def test_clean_adds_keys_without_touching_name_or_brand():
    raw = pd.DataFrame([{
        "uniq_id": "a1", "product_name": "BIBA Women's  Kurta", "brand": "Aruna-Fashions",
        "sales_price": "799", "weight": "999999999", "rating": "4.0",
        "product_details__k_v_pairs": None, "sales_rank_in_parent_category": None,
        "sales_rank_in_child_category": None, "medium": None, "browsenode": None,
    }])
    row = clean(raw).iloc[0]
    assert row["name"] == "BIBA Women's  Kurta"
    assert row["name_key"] == "biba womens kurta"
    assert row["brand"] == "aruna-fashions"
    assert row["brand_key"] == "arunafashions"
