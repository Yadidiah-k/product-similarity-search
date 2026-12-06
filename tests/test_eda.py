import pandas as pd
import pytest

from similarity import eda

RAW_COLUMNS = [
    "uniq_id", "crawl_timestamp", "asin", "product_url", "product_name", "image_urls__small",
    "medium", "large", "browsenode", "brand", "sales_price", "weight", "rating",
    "sales_rank_in_parent_category", "sales_rank_in_child_category", "delivery_type",
    "meta_keywords", "amazon_prime__y_or_n", "parent___child_category__all",
    "best_seller_tag__y_or_n", "other_items_customers_buy", "product_details__k_v_pairs",
    "discount_percentage", "colour", "no__of_reviews", "seller_name", "seller_id",
    "left_in_stock", "no__of_offers", "no__of_sellers", "technical_details__k_v_pairs",
    "formats___editions", "name_of_author_for_books",
]


def _row(**kw):
    base = dict.fromkeys(RAW_COLUMNS)
    base.update(
        crawl_timestamp="2020-02-07 05:11:36 +0000", delivery_type="fulfilled_by_merchant",
        amazon_prime__y_or_n="N", best_seller_tag__y_or_n="N", weight="999999999", rating="4.0",
        product_url="https://www.amazon.in/x/dp/B000000001/", meta_keywords="n",
    )
    base.update(kw)
    return base


@pytest.fixture
def raw():
    return pd.DataFrame([
        _row(uniq_id="1", asin="A1", product_name="Women Red Cotton Kurta", brand="BIBA",
             sales_price="500", medium="http://i/1.jpg", browsenode="10",
             sales_rank_in_child_category={"WomensKurtasKurtis": "#1"},
             sales_rank_in_parent_category={"ClothingAccessories": "#1"},
             product_details__k_v_pairs={"Customer_Reviews": "4.0 out of 5 stars 2 customer reviews",
                                         "Date_first_available_at_Amazon_in": "8 June 2019"},
             colour="Red|Blue", other_items_customers_buy="Men Shirt | Women Red Cotton Kurta"),
        _row(uniq_id="2", asin="A1", product_name="Women Red Cotton Kurta", brand="Generic",
             sales_price="520", medium="http://i/1.jpg", browsenode="10", weight="249 g"),
        _row(uniq_id="3", asin="A3", product_name="Men Black Shirt", sales_price="900",
             medium="http://i/3.jpg|http://i/4.jpg", browsenode="11",
             sales_rank_in_child_category={"MensT_Shirts": "#2"}),
    ])


def test_identity_counts_duplicate_asin(raw):
    keys = eda.identity(raw)["Keys"].set_index("metric")["value"]
    assert keys["unique asin"] == 2
    assert keys["rows belonging to a repeated asin"] == 2


def test_brand_treats_generic_as_uninformative(raw):
    cov = eda.brand(raw)["Brand coverage"].set_index("metric")["value"]
    assert cov["brand present"] == 2
    assert cov["informative brand (present and not generic/unbranded/na/none)"] == 1


def test_gender_words_do_not_confuse_men_and_women(raw):
    t = eda.keyword_coverage(raw)["Gender / age words"].set_index("term")
    assert t.loc["women/ladies", "rows_in_name"] == 2
    assert t.loc["men/gents", "rows_in_name"] == 1          # "Women" must not count as "men"
    assert t.loc["men/gents", "rows_in_child_category"] == 1  # "WomensKurtas..." must not count


def test_every_section_runs_and_report_renders(raw):
    report = eda.build_report(raw)
    for title, _ in eda.SECTIONS:
        assert title in report


def test_weight_counts_placeholders(raw):
    w = eda.weight(raw)["Weight column"].set_index("metric")["value"]
    assert w["placeholder 999999999"] == 2
