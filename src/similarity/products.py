from __future__ import annotations

from pathlib import Path

import pandas as pd

from similarity.cleaning import clean_products, load_raw_products
from similarity.config import Settings, get_settings
from similarity.features import add_features


def prepare_products(raw: pd.DataFrame, settings: Settings | None = None) -> pd.DataFrame:
    return add_features(clean_products(raw, settings))


def load_and_prepare_products(path: Path | None = None, settings: Settings | None = None) -> pd.DataFrame:
    return prepare_products(load_raw_products(path), settings)
