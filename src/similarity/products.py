from __future__ import annotations

from pathlib import Path

import pandas as pd

from similarity.cleaning import clean_products, load_raw_products
from similarity.config import Settings
from similarity.duplicates import add_duplicate_groups
from similarity.features import add_features


def prepare_products(raw: pd.DataFrame, settings: Settings | None = None) -> pd.DataFrame:
    products = clean_products(raw, settings)
    products = add_features(products)
    return add_duplicate_groups(products, settings)


def load_and_prepare_products(path: Path | None = None, settings: Settings | None = None) -> pd.DataFrame:
    return prepare_products(load_raw_products(path), settings)
