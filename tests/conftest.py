from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from similarity.config import Settings
from similarity.fast_scoring import ScoringArrays
from similarity.index import build_text_index
from similarity.scoring import AttributeWeights
from similarity.search import SimilaritySearch

COLUMNS = ["product_id", "name", "gender_age", "duplicate_group", "child_category", "browsenode", "fabric", "price", "rating_adjusted", "direction"]

CATALOGUE = [
    ("query", "Women's cotton kurta", "women", 1, "kurtas", "node_kurta", "cotton", 500.0, 4.0, [1.0, 0.00, 0.0]),
    ("query_relisted", "Women's cotton kurta", "women", 1, "kurtas", "node_kurta", "cotton", 510.0, 4.0, [1.0, 0.01, 0.0]),
    ("mens_shirt_a", "Men's cotton shirt", "men", 2, "shirts", "node_shirt", "cotton", 500.0, 4.0, [1.0, 0.02, 0.0]),
    ("mens_shirt_b", "Men's cotton shirt", "men", 3, "shirts", "node_shirt", "cotton", 500.0, 4.0, [1.0, 0.03, 0.0]),
    ("unisex_kurta", "Unisex cotton kurta", "unisex", 4, "kurtas", "node_kurta", "cotton", 500.0, 4.0, [1.0, 0.20, 0.0]),
    ("unknown_kurta", "Cotton kurta", None, 5, "kurtas", "node_kurta", "cotton", 500.0, 4.0, [1.0, 0.25, 0.0]),
    ("kurta_well_rated", "Women's rayon kurta", "women", 6, "kurtas", "node_kurta", "rayon", 500.0, 4.6, [1.0, 0.30, 0.0]),
    ("kurta_poorly_rated", "Women's rayon kurta", "women", 7, "kurtas", "node_kurta", "rayon", 500.0, 3.1, [1.0, 0.30, 0.0]),
    ("kurta_set_a", "Women's kurta set", "women", 8, "kurtas", "node_kurta_set", "silk", 1500.0, 4.0, [1.0, 0.45, 0.0]),
    ("kurta_set_b", "Women's kurta set", "women", 8, "kurtas", "node_kurta_set", "silk", 1490.0, 4.0, [1.0, 0.46, 0.0]),
    ("leggings", "Women's leggings", "women", 9, "leggings", "node_leggings", "cotton", 300.0, 4.0, [0.6, 0.8, 0.0]),
    ("boys_tshirt", "Boys' T-shirt", "boys", 10, "t-shirts", "node_tshirt", "cotton", 300.0, 4.0, [0.0, 1.0, 0.3]),
    ("baby_tshirt", "Baby T-shirt", "baby", 11, "t-shirts", "node_tshirt", "cotton", 280.0, 4.0, [0.0, 1.0, 0.35]),
    ("saree", "Women's silk saree", "women", 12, "sarees", "node_saree", "silk", 2500.0, 4.0, [0.0, 0.0, 1.0]),
]


def catalogue_products() -> pd.DataFrame:
    products = pd.DataFrame(CATALOGUE, columns=COLUMNS).drop(columns="direction")
    products["brand_match_key"] = None
    products["color"] = None
    products["color_family"] = None
    products["weight_g"] = np.nan
    products["gender_age"] = products["gender_age"].astype(object)
    return products


def catalogue_vectors() -> np.ndarray:
    vectors = np.array([row[-1] for row in CATALOGUE], dtype=np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def build_search(settings: Settings) -> SimilaritySearch:
    products = catalogue_products()
    vectors = catalogue_vectors()
    weights = AttributeWeights.from_products(products)
    return SimilaritySearch(
        products=products,
        text_vectors=vectors,
        text_index=build_text_index(vectors, settings),
        image_vectors=None,
        has_photo_vector=None,
        attribute_weights=weights,
        scoring_arrays=ScoringArrays.from_products(products, weights),
        row_of_product=pd.Series(np.arange(len(products)), index=products["product_id"]),
        product_ids=products["product_id"].to_numpy(),
        settings=settings,
    )


@pytest.fixture
def test_settings() -> Settings:
    return Settings(use_image_feature=False, candidate_pool_size=20, max_candidate_pool_size=20)


@pytest.fixture
def search(test_settings: Settings) -> SimilaritySearch:
    return build_search(test_settings)
