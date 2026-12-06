import numpy as np
import pandas as pd

from similarity.data import load_raw


def split_titles(field: object) -> list[str]:
    if not isinstance(field, str):
        return []
    return [title.strip() for title in field.split("|") if title.strip()]


def build_name_to_positions(products: pd.DataFrame) -> dict[str, list[int]]:
    positions: dict[str, list[int]] = {}
    for position, name in enumerate(products["name"].str.strip()):
        positions.setdefault(name, []).append(position)
    return positions


def resolve_title(title: str, name_to_positions: dict[str, list[int]]) -> int | None:
    matches = name_to_positions.get(title, [])
    return matches[0] if len(matches) == 1 else None


def collect_raw_titles(products: pd.DataFrame) -> pd.Series:
    raw = load_raw().set_index("uniq_id")["other_items_customers_buy"]
    return raw.reindex(products["product_id"]).reset_index(drop=True)


def collect_target_positions(products: pd.DataFrame) -> dict[int, set[int]]:
    name_to_positions = build_name_to_positions(products)
    dup_group = products["dup_group"].to_numpy()
    targets: dict[int, set[int]] = {}
    for query, field in enumerate(collect_raw_titles(products)):
        resolved = {resolve_title(title, name_to_positions) for title in split_titles(field)}
        kept = {t for t in resolved if t is not None and dup_group[t] != dup_group[query]}
        if kept:
            targets[query] = kept
    return targets


def split_queries(queries: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    shuffled = np.random.default_rng(seed).permutation(queries)
    half = len(shuffled) // 2
    return np.sort(shuffled[:half]), np.sort(shuffled[half:])
