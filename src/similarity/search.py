from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from similarity.config import Settings, get_settings
from similarity.embeddings import load_text_embeddings
from similarity.fast_scoring import ScoringArrays, compute_gender_age_mask, keep_one_per_duplicate_group, score_candidates_fast
from similarity.images import load_image_vectors
from similarity.index import load_text_index, nearest_rows
from similarity.products import load_products
from similarity.scoring import AttributeWeights, image_similarity, load_importance_multipliers

CHILDREN_GROUPS = {"boys", "girls", "kids", "baby"}
COMPATIBLE_GENDER_AGE = {"men": {"men"}, "women": {"women"}, **{group: CHILDREN_GROUPS for group in CHILDREN_GROUPS}}
FITS_EVERYONE = "unisex"


def gender_age_is_compatible(query_group: object, candidate_groups: pd.Series) -> pd.Series:
    if pd.isna(query_group) or query_group == FITS_EVERYONE:
        return pd.Series(True, index=candidate_groups.index)
    allowed = COMPATIBLE_GENDER_AGE.get(query_group, {query_group})
    return candidate_groups.isna() | (candidate_groups == FITS_EVERYONE) | candidate_groups.isin(allowed)


def one_per_duplicate_group(scored: pd.DataFrame, products: pd.DataFrame) -> pd.DataFrame:
    groups = products.loc[scored.index, "duplicate_group"]
    return scored[~groups.duplicated()]


class ProductNotFoundError(KeyError):
    pass


class InvalidRequestError(ValueError):
    pass


def check_num_similar(num_similar: int, settings: Settings) -> None:
    if not 1 <= num_similar <= settings.max_similar_products:
        raise InvalidRequestError(f"num_similar must be between 1 and {settings.max_similar_products}, got {num_similar}")


@dataclass
class SimilaritySearch:
    products: pd.DataFrame
    text_vectors: np.ndarray
    text_index: object
    image_vectors: np.ndarray | None
    has_photo_vector: np.ndarray | None
    attribute_weights: AttributeWeights
    scoring_arrays: ScoringArrays
    row_of_product: pd.Series
    product_ids: np.ndarray
    settings: Settings

    @classmethod
    def load(cls, settings: Settings | None = None) -> SimilaritySearch:
        settings = settings or get_settings()
        products = load_products(settings)
        image_vectors, has_photo_vector = load_image_vectors(products, settings) if settings.use_image_feature else (None, None)
        attribute_weights = AttributeWeights.from_products(products, load_importance_multipliers(settings))
        return cls(
            products=products,
            text_vectors=load_text_embeddings(products, settings),
            text_index=load_text_index(products, settings),
            image_vectors=image_vectors,
            has_photo_vector=has_photo_vector,
            attribute_weights=attribute_weights,
            scoring_arrays=ScoringArrays.from_products(products, attribute_weights),
            row_of_product=pd.Series(np.arange(len(products)), index=products["product_id"]),
            product_ids=products["product_id"].to_numpy(),
            settings=settings,
        )

    def row_of(self, product_id: str) -> int:
        if product_id not in self.row_of_product.index:
            raise ProductNotFoundError(product_id)
        return int(self.row_of_product[product_id])

    def candidate_rows(self, query_row: int, pool_size: int) -> np.ndarray:
        rows = nearest_rows(self.text_index, self.text_vectors[query_row], pool_size)
        arrays = self.scoring_arrays
        not_the_query_or_its_duplicates = arrays.duplicate_group[rows] != arrays.duplicate_group[query_row]
        right_gender_age = compute_gender_age_mask(
            arrays.gender_age[query_row], arrays.gender_age[rows], FITS_EVERYONE, COMPATIBLE_GENDER_AGE
        )
        return rows[not_the_query_or_its_duplicates & right_gender_age]

    def image_scores(self, query_row: int, rows: np.ndarray) -> np.ndarray | None:
        if self.image_vectors is None:
            return None
        return image_similarity(
            self.image_vectors[query_row],
            self.image_vectors[rows],
            bool(self.has_photo_vector[query_row]),
            self.has_photo_vector[rows],
        )

    def rank_similar_products(self, product_id: str, num_similar: int) -> pd.DataFrame:
        check_num_similar(num_similar, self.settings)
        query_row = self.row_of(product_id)
        pool_size = self.settings.candidate_pool_size
        while True:
            best = self.best_candidates(query_row, pool_size)
            if len(best) >= num_similar or pool_size >= self.settings.max_candidate_pool_size:
                break
            pool_size = min(pool_size * 2, self.settings.max_candidate_pool_size)
        return best.head(num_similar)

    def explain_similar_products(self, product_id: str, num_similar: int) -> pd.DataFrame:
        best = self.rank_similar_products(product_id, num_similar)
        return self.products.loc[best.index, ["product_id", "name"]].join(best)

    def best_candidates(self, query_row: int, pool_size: int) -> pd.DataFrame:
        rows = self.candidate_rows(query_row, pool_size)
        text_similarity = self.text_vectors[rows] @ self.text_vectors[query_row]
        scored = score_candidates_fast(
            self.scoring_arrays, query_row, rows, text_similarity, self.image_scores(query_row, rows), self.settings
        )
        return keep_one_per_duplicate_group(scored, self.scoring_arrays)

    def find_similar_products(self, product_id: str, num_similar: int) -> list[str]:
        best = self.rank_similar_products(product_id, num_similar)
        return self.product_ids[best.index.to_numpy()].tolist()


@lru_cache
def default_search() -> SimilaritySearch:
    return SimilaritySearch.load()


def find_similar_products(product_id: str, num_similar: int) -> list[str]:
    return default_search().find_similar_products(product_id, num_similar)
