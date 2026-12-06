"""Duplicate handling.

Two kinds of duplicate, handled by two functions:
  * exact duplicate: the same listing crawled more than once. They share an
    identifier (here the ASIN), so no judgement is needed. `drop_exact_duplicates`.
  * near duplicate: different listings of what may be the same product
    (a size variant, a re-listing). That needs judgement: `find_near_duplicates`.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations

import pandas as pd

from similarity.config import get_settings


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


@dataclass(frozen=True)
class NearDuplicateColumns:
    name_key: str = "name_key"
    brand_key: str = "brand_key"
    price: str = "price"
    color: str = "color"
    image: str = "image_url"


class _UnionFind:

    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def _price_compatible(a: float, b: float, tolerance: float) -> bool:
    if pd.isna(a) or pd.isna(b):
        return True
    low, high = min(a, b), max(a, b)
    return high <= low * (1 + tolerance)


def _color_compatible(a: object, b: object) -> bool:
    return pd.isna(a) or pd.isna(b) or a == b


def find_near_duplicates(
    df: pd.DataFrame,
    *,
    price_tolerance: float | None = None,
    image_veto: bool | None = None,
    columns: NearDuplicateColumns = NearDuplicateColumns(),
) -> pd.Series:
    s = get_settings()
    tolerance = s.near_dup_price_tolerance if price_tolerance is None else price_tolerance
    veto = s.near_dup_image_veto if image_veto is None else image_veto
    c = columns

    price = df[c.price].to_numpy(dtype=float)
    color = df[c.color].to_numpy(dtype=object)
    image = df[c.image].to_numpy(dtype=object)

    def compatible(i: int, j: int) -> bool:
        return _price_compatible(price[i], price[j], tolerance) and _color_compatible(color[i], color[j])

    def photos_differ(i: int, j: int) -> bool:
        return pd.notna(image[i]) and pd.notna(image[j]) and image[i] != image[j]

    uf = _UnionFind(len(df))


    by_image: dict[object, list[int]] = defaultdict(list)
    for pos, url in enumerate(image):
        if pd.notna(url):
            by_image[url].append(pos)
    for members in by_image.values():
        for i, j in combinations(members, 2):
            if compatible(i, j):
                uf.union(i, j)


    by_text: dict[tuple[object, object], list[int]] = defaultdict(list)
    for pos, (brand, name) in enumerate(zip(df[c.brand_key], df[c.name_key])):
        if pd.notna(name):
            by_text[(None if pd.isna(brand) else brand, name)].append(pos)
    for members in by_text.values():
        for i, j in combinations(members, 2):
            if compatible(i, j) and not (veto and photos_differ(i, j)):
                uf.union(i, j)

    roots = [uf.find(i) for i in range(len(df))]
    first_seen: dict[int, int] = {}
    ids = [first_seen.setdefault(r, len(first_seen)) for r in roots]
    return pd.Series(ids, index=df.index, name="dup_group")
