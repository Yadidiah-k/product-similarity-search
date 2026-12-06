import pandas as pd
import pytest

from similarity.duplicates import drop_exact_duplicates


def _df(rows):
    return pd.DataFrame(rows, columns=["id", "asin", "price", "crawl"])


def test_keeps_one_row_per_key():
    df = _df([
        ("a", "X1", 10, "2020-02-06"), ("b", "X1", 10, "2020-02-07"), ("c", "X2", 20, "2020-02-06"),
    ])
    out = drop_exact_duplicates(df, "asin", "crawl")
    assert sorted(out["asin"]) == ["X1", "X2"]


def test_most_complete_copy_wins_over_newer_copy():
    df = _df([("old_full", "X1", 10, "2020-02-06"), ("new_empty", "X1", None, "2020-02-07")])
    out = drop_exact_duplicates(df, "asin", "crawl")
    assert out["id"].tolist() == ["old_full"]


def test_latest_crawl_breaks_a_completeness_tie():
    df = _df([("old", "X1", 10, "2020-02-06"), ("new", "X1", 11, "2020-02-07")])
    assert drop_exact_duplicates(df, "asin", "crawl")["id"].tolist() == ["new"]


def test_first_row_wins_when_everything_ties():
    df = _df([("first", "X1", 10, "2020-02-06"), ("second", "X1", 10, "2020-02-06")])
    assert drop_exact_duplicates(df, "asin", "crawl")["id"].tolist() == ["first"]
    assert drop_exact_duplicates(df, "asin")["id"].tolist() == ["first"]   # no tiebreak column


def test_missing_tiebreak_value_loses():
    df = _df([("no_time", "X1", 10, None), ("timed", "X1", 10, "2020-02-06")])
    assert drop_exact_duplicates(df, "asin", "crawl")["id"].tolist() == ["timed"]


def test_null_keys_are_never_merged():
    df = _df([("a", None, 1, "t"), ("b", None, 2, "t"), ("c", "X1", 3, "t")])
    out = drop_exact_duplicates(df, "asin", "crawl")
    assert sorted(out["id"]) == ["a", "b", "c"]


def test_survivors_keep_input_order_and_index_is_reset():
    df = _df([
        ("a", "X1", 10, "2020-02-06"), ("b", "X2", 20, "2020-02-06"),
        ("c", "X1", 11, "2020-02-07"), ("d", "X3", 30, "2020-02-06"),
    ])
    out = drop_exact_duplicates(df, "asin", "crawl")
    assert out["id"].tolist() == ["b", "c", "d"]
    assert out.index.tolist() == [0, 1, 2]


def test_input_is_not_modified_and_no_helper_column_leaks():
    df = _df([("a", "X1", 10, "t"), ("b", "X1", 10, "t")])
    before = df.copy()
    out = drop_exact_duplicates(df, "asin", "crawl")
    pd.testing.assert_frame_equal(df, before)
    assert list(out.columns) == list(df.columns)


def test_works_with_dict_cells_like_the_raw_data():
    df = pd.DataFrame({
        "asin": ["X1", "X1"], "crawl": ["t1", "t2"],
        "details": [{"k": "v"}, None],
    })
    assert drop_exact_duplicates(df, "asin", "crawl")["crawl"].tolist() == ["t1"]


def test_unknown_columns_fail_loudly():
    df = _df([("a", "X1", 1, "t")])
    with pytest.raises(KeyError, match="Key column"):
        drop_exact_duplicates(df, "nope")
    with pytest.raises(KeyError, match="Tiebreak column"):
        drop_exact_duplicates(df, "asin", "nope")
