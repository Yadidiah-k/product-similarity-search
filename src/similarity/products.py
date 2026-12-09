from __future__ import annotations

from pathlib import Path

import pandas as pd

from similarity.cleaning import clean_products, load_raw_products
from similarity.config import Settings, get_settings
from similarity.duplicates import add_duplicate_groups
from similarity.features import add_features


def prepare_products(raw: pd.DataFrame, settings: Settings | None = None) -> pd.DataFrame:
    products = clean_products(raw, settings)
    products = add_features(products)
    return add_duplicate_groups(products, settings)


def load_and_prepare_products(path: Path | None = None, settings: Settings | None = None) -> pd.DataFrame:
    return prepare_products(load_raw_products(path), settings)


def products_path(settings: Settings) -> Path:
    return settings.artifacts_dir / settings.products_file


def save_products(products: pd.DataFrame, settings: Settings | None = None) -> Path:
    settings = settings or get_settings()
    settings.artifacts_dir.mkdir(parents=True, exist_ok=True)
    products.to_parquet(products_path(settings), index=False)
    return products_path(settings)


def load_products(settings: Settings | None = None) -> pd.DataFrame:
    settings = settings or get_settings()
    if not products_path(settings).exists():
        raise FileNotFoundError(f"No product table at {products_path(settings)}. Run scripts/build_artifacts.py first.")
    return pd.read_parquet(products_path(settings))
