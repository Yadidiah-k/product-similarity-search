"""Duplicate handling.

Two kinds of duplicate, handled by two functions:
  * exact duplicate: the same listing crawled more than once. They share an
    identifier (here the ASIN), so no judgement is needed. `drop_exact_duplicates`.
  * near duplicate: different listings of what may be the same product.
    That needs judgement and is handled separately (not in this file yet).
"""

from __future__ import annotations

import pandas as pd


def drop_exact_duplicates(df: pd.DataFrame, key: str, tiebreak: str | None = None) -> pd.DataFrame:
    """Keep one row per value of `key`.

    Which copy survives (rules applied in this order):
      1. the copy with the most non-null cells (the most complete record);
      2. if still tied, the copy with the largest `tiebreak` value
         (for a crawl timestamp that means the latest crawl);
      3. if still tied, the copy that appears first in the input.

    Rows whose `key` is null are never treated as duplicates of each other:
    "unknown id" does not mean "same id", so all of them are kept.

    The input is not modified. Surviving rows keep their original order and
    the index is reset.
    """
    if key not in df.columns:
        raise KeyError(f"Key column '{key}' not found. Columns: {list(df.columns)}")
    if tiebreak is not None and tiebreak not in df.columns:
        raise KeyError(f"Tiebreak column '{tiebreak}' not found. Columns: {list(df.columns)}")

    ranked = df.assign(_filled=df.notna().sum(axis=1))
    sort_cols = ["_filled"] + ([tiebreak] if tiebreak else [])
    # Stable sort: rows that tie on every sort column stay in input order, so the first one wins.
    ranked = ranked.sort_values(sort_cols, ascending=False, kind="stable")

    is_repeat = ranked[key].duplicated() & ranked[key].notna()  # first in ranked order is not a repeat
    survivors = ranked[~is_repeat]
    return survivors.sort_index().drop(columns="_filled").reset_index(drop=True)
