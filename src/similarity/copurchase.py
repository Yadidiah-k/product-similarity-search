from __future__ import annotations

import pandas as pd


def split_copurchased_titles(field: object) -> list[str]:
    if not isinstance(field, str):
        return []
    return [title.strip() for title in field.split("|") if title.strip()]


def positions_by_exact_name(products: pd.DataFrame) -> dict[str, list[int]]:
    positions: dict[str, list[int]] = {}
    for position, name in enumerate(products["name"].str.strip()):
        positions.setdefault(name, []).append(position)
    return positions


def resolve_title_to_position(title: str, name_positions: dict[str, list[int]]) -> int | None:
    matches = name_positions.get(title, [])
    return matches[0] if len(matches) == 1 else None


def copurchased_titles_per_product(products: pd.DataFrame, raw: pd.DataFrame) -> pd.Series:
    titles = raw.drop_duplicates("uniq_id").set_index("uniq_id")["other_items_customers_buy"]
    return titles.reindex(products["product_id"]).reset_index(drop=True)


def find_copurchase_pairs(products: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    name_positions = positions_by_exact_name(products)
    name_keys = products["name_match_key"].to_numpy()
    pairs = []
    for query, field in enumerate(copurchased_titles_per_product(products, raw)):
        for title in split_copurchased_titles(field):
            target = resolve_title_to_position(title, name_positions)
            if target is not None and target != query and name_keys[target] != name_keys[query]:
                pairs.append((query, target))
    return pd.DataFrame(pairs, columns=["query", "target"]).drop_duplicates().reset_index(drop=True)
