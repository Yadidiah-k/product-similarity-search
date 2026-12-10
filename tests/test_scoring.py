import numpy as np
import pytest

from similarity.fast_scoring import compute_attribute_similarity, compute_log_closeness, fuse_ranks, rank_with_unknown_in_the_middle


def row(search, product_id):
    return search.row_of(product_id)


def test_closeness_is_one_when_equal_half_at_twice_and_zero_at_four_times():
    closeness = compute_log_closeness(100.0, np.array([100.0, 200.0, 50.0, 400.0, 1000.0]), 4.0)
    assert closeness == pytest.approx([1.0, 0.5, 0.5, 0.0, 0.0])


def test_unknown_attribute_is_not_a_mismatch(search, test_settings):
    arrays = search.scoring_arrays
    query = row(search, "query")
    candidates = np.array([row(search, "unisex_kurta"), row(search, "kurta_well_rated")])
    scores = compute_attribute_similarity(arrays, query, candidates, test_settings)
    unknown_gender = compute_attribute_similarity(arrays, query, np.array([row(search, "unknown_kurta")]), test_settings)
    assert unknown_gender[0] == pytest.approx(1.0)
    assert scores[1] < 1.0


def test_unknown_signal_gets_the_middle_rank():
    ranks = rank_with_unknown_in_the_middle(np.array([0.9, np.nan, 0.1, 0.5, np.nan]))
    assert ranks.tolist() == [1.0, 3.0, 3.0, 2.0, 3.0]


def test_ties_share_the_average_rank():
    ranks = rank_with_unknown_in_the_middle(np.array([0.5, 0.5, 0.1]))
    assert ranks.tolist() == [1.5, 1.5, 3.0]


def test_a_signal_with_no_values_does_not_vote():
    signals = {"text": np.array([0.9, 0.1]), "image": np.array([np.nan, np.nan])}
    ranks = {name: rank_with_unknown_in_the_middle(values) for name, values in signals.items()}
    assert fuse_ranks(signals, ranks, 60) == pytest.approx([1 / 61, 1 / 62])


def test_fusion_weight_scales_a_signals_vote():
    signals = {"text": np.array([0.9, 0.1]), "attributes": np.array([0.1, 0.9])}
    ranks = {name: rank_with_unknown_in_the_middle(values) for name, values in signals.items()}
    fused = fuse_ranks(signals, ranks, 60, {"text": 1.0, "attributes": 3.0})
    assert fused[1] > fused[0]
