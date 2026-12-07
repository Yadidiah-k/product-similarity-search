from __future__ import annotations

import math

import pandas as pd

SUMMARY_COLUMNS = ["product_id", "name", "brand", "price", "image_url", "child_category", "gender_age", "rating", "review_count"]


def clean_value(value: object) -> object:
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


def split_category_words(category: object) -> str | None:
    if not isinstance(category, str) or not category:
        return None
    words = []
    for character in category:
        if character.isupper() and words:
            words.append(" ")
        words.append(character)
    return "".join(words)


class ProductCatalogue:
    def __init__(self, products: pd.DataFrame):
        available = [column for column in SUMMARY_COLUMNS if column in products.columns]
        self.products = products[available].reset_index(drop=True)
        self.position_by_id = {product_id: position for position, product_id in enumerate(self.products["product_id"])}
        self.searchable_names = self.products["name"].fillna("").str.lower()
        review_counts = self.products["review_count"] if "review_count" in self.products else pd.Series(0, index=self.products.index)
        self.popularity = review_counts.fillna(0)

    def __len__(self) -> int:
        return len(self.products)

    def describe_product(self, position: int) -> dict:
        row = self.products.iloc[position]
        summary = {column: clean_value(row[column]) for column in self.products.columns}
        summary["category"] = split_category_words(summary.get("child_category"))
        return summary

    def find_product(self, product_id: str) -> dict | None:
        position = self.position_by_id.get(product_id)
        return None if position is None else self.describe_product(position)

    def find_products(self, product_ids: list[str]) -> list[dict]:
        return [summary for summary in map(self.find_product, product_ids) if summary is not None]

    def search_by_name(self, query: str, limit: int) -> list[dict]:
        words = [word for word in query.lower().split() if word]
        if not words:
            return []
        matches = pd.Series(True, index=self.products.index)
        for word in words:
            matches &= self.searchable_names.str.contains(word, regex=False)
        ranked = self.popularity[matches].sort_values(ascending=False, kind="stable").head(limit)
        return [self.describe_product(position) for position in ranked.index]

    def sample_products(self, count: int, seed: int | None = None) -> list[dict]:
        with_images = self.products.index[self.products["image_url"].notna()] if "image_url" in self.products else self.products.index
        chosen = pd.Series(with_images).sample(n=min(count, len(with_images)), random_state=seed)
        return [self.describe_product(position) for position in chosen]
