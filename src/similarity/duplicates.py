from __future__ import annotations

from collections import defaultdict
from itertools import combinations

import pandas as pd

from similarity.config import Settings, get_settings


class ProductGroups:
    def __init__(self, product_count: int):
        self.parent = list(range(product_count))

    def group_of(self, row: int) -> int:
        while self.parent[row] != row:
            self.parent[row] = self.parent[self.parent[row]]
            row = self.parent[row]
        return row

    def merge(self, first_row: int, second_row: int) -> None:
        first_group, second_group = self.group_of(first_row), self.group_of(second_row)
        if first_group != second_group:
            self.parent[max(first_group, second_group)] = min(first_group, second_group)

    def numbered_groups(self) -> list[int]:
        numbers: dict[int, int] = {}
        return [numbers.setdefault(self.group_of(row), len(numbers)) for row in range(len(self.parent))]


def prices_are_close(first_price: float, second_price: float, tolerance: float) -> bool:
    if pd.isna(first_price) or pd.isna(second_price):
        return True
    lower, higher = min(first_price, second_price), max(first_price, second_price)
    return higher <= lower * (1 + tolerance)


def colours_agree(first_colour: object, second_colour: object) -> bool:
    return pd.isna(first_colour) or pd.isna(second_colour) or first_colour == second_colour


def photos_differ(first_photo: object, second_photo: object) -> bool:
    return pd.notna(first_photo) and pd.notna(second_photo) and first_photo != second_photo


def rows_sharing_a_photo(products: pd.DataFrame) -> list[list[int]]:
    rows_by_photo: dict[str, list[int]] = defaultdict(list)
    for row, photo in enumerate(products["image_url"]):
        if pd.notna(photo):
            rows_by_photo[photo].append(row)
    return [rows for rows in rows_by_photo.values() if len(rows) > 1]


def rows_sharing_brand_and_name(products: pd.DataFrame) -> list[list[int]]:
    rows_by_brand_and_name: dict[tuple, list[int]] = defaultdict(list)
    for row, (brand, name) in enumerate(zip(products["brand_match_key"], products["name_match_key"])):
        if pd.notna(name):
            rows_by_brand_and_name[(None if pd.isna(brand) else brand, name)].append(row)
    return [rows for rows in rows_by_brand_and_name.values() if len(rows) > 1]


def find_duplicate_groups(products: pd.DataFrame, settings: Settings) -> list[int]:
    prices = products["price"].to_numpy(dtype=float)
    colours = products["color"].to_numpy(dtype=object)
    photos = products["image_url"].to_numpy(dtype=object)

    def is_same_listing(first: int, second: int) -> bool:
        return (
            prices_are_close(prices[first], prices[second], settings.duplicate_price_tolerance)
            and colours_agree(colours[first], colours[second])
        )

    groups = ProductGroups(len(products))

    for rows in rows_sharing_a_photo(products):
        for first, second in combinations(rows, 2):
            if is_same_listing(first, second):
                groups.merge(first, second)

    for rows in rows_sharing_brand_and_name(products):
        for first, second in combinations(rows, 2):
            different_photos = settings.duplicate_requires_same_photo and photos_differ(photos[first], photos[second])
            if is_same_listing(first, second) and not different_photos:
                groups.merge(first, second)

    return groups.numbered_groups()


def add_duplicate_groups(products: pd.DataFrame, settings: Settings | None = None) -> pd.DataFrame:
    settings = settings or get_settings()
    return products.assign(duplicate_group=find_duplicate_groups(products, settings))
