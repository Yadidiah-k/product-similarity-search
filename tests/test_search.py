import pytest

from conftest import build_search
from similarity.config import Settings
from similarity.search import InvalidRequestError, ProductNotFoundError


def test_returns_the_requested_number_of_ids(search):
    results = search.find_similar_products("query", 5)
    assert len(results) == 5
    assert all(isinstance(product_id, str) for product_id in results)


def test_never_returns_the_query_or_its_relisting(search):
    results = search.find_similar_products("query", 10)
    assert "query" not in results
    assert "query_relisted" not in results


def test_womens_query_never_returns_mens_items(search):
    results = search.find_similar_products("query", 10)
    assert "mens_shirt_a" not in results
    assert "mens_shirt_b" not in results


def test_unisex_and_unknown_groups_are_kept(search):
    results = search.find_similar_products("query", 10)
    assert "unisex_kurta" in results
    assert "unknown_kurta" in results


def test_childrens_groups_are_compatible_with_each_other(search):
    assert "baby_tshirt" in search.find_similar_products("boys_tshirt", 10)


def test_near_duplicates_collapse_to_one_result(search):
    results = search.find_similar_products("query", 10)
    assert ("kurta_set_a" in results) != ("kurta_set_b" in results)


def test_rating_breaks_an_exact_tie(search):
    results = search.find_similar_products("query", 10)
    assert results.index("kurta_well_rated") < results.index("kurta_poorly_rated")


def test_same_item_type_ranks_above_a_different_one(search):
    results = search.find_similar_products("query", 10)
    assert results.index("unisex_kurta") < results.index("leggings")


def test_results_are_the_same_on_every_call(search):
    assert search.find_similar_products("query", 6) == search.find_similar_products("query", 6)


def test_pool_widens_when_the_filter_leaves_too_few():
    narrow = Settings(use_image_feature=False, candidate_pool_size=3, max_candidate_pool_size=3)
    widening = Settings(use_image_feature=False, candidate_pool_size=3, max_candidate_pool_size=12)
    assert len(build_search(narrow).find_similar_products("query", 4)) < 4
    assert len(build_search(widening).find_similar_products("query", 4)) == 4


def test_unknown_product_raises_product_not_found(search):
    with pytest.raises(ProductNotFoundError):
        search.find_similar_products("no_such_product", 5)


@pytest.mark.parametrize("num_similar", [0, 51])
def test_out_of_range_num_similar_is_rejected(search, num_similar):
    with pytest.raises(InvalidRequestError):
        search.find_similar_products("query", num_similar)


def test_explain_returns_the_signals_behind_each_result(search):
    explained = search.explain_similar_products("query", 3)
    assert list(explained["product_id"]) == search.find_similar_products("query", 3)
    assert {"text", "attributes", "fused_score"} <= set(explained.columns)
