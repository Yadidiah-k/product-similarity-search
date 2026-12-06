from __future__ import annotations

from functools import lru_cache
from typing import List

import numpy as np
import pandas as pd

from similarity.ann_index import build_search_hnsw_index, load_hnsw_index_if_current
from similarity.config import Settings, get_settings
from similarity.embeddings import load_text_embeddings
from similarity.filters import select_compatible_gender_age
from similarity.image_steps import load_image_embeddings
from similarity.scoring import FEATURE_NAMES, compute_image_similarity, score_candidates


class ProductNotFoundError(KeyError):
    pass


class SimilaritySearcher:
    def __init__(
        self,
        products: pd.DataFrame,
        text_embeddings: np.ndarray,
        settings: Settings | None = None,
        image_vectors: np.ndarray | None = None,
        image_valid: np.ndarray | None = None,
        retrieval_index=None,
    ):
        self.settings = settings or get_settings()
        self.products = products.reset_index(drop=True)
        self.text_embeddings = text_embeddings
        self.image_vectors = image_vectors
        self.image_valid = image_valid
        self.retrieval_index = retrieval_index
        self.position_by_product_id = {pid: position for position, pid in enumerate(self.products["product_id"])}
        self.dup_group = self.products["dup_group"].to_numpy()
        self.group_sizes = np.bincount(self.dup_group)

    @classmethod
    def from_artifacts(cls, settings: Settings | None = None) -> SimilaritySearcher:
        settings = settings or get_settings()
        products = pd.read_parquet(settings.artifacts_dir / settings.products_table_file)
        text_embeddings = load_text_embeddings(products, settings)
        image_vectors = image_valid = None
        if "image_embedding_row" in products.columns:
            image_vectors, image_valid = load_image_embeddings(products, settings)
        index = None
        if settings.retrieval_backend == "hnsw":
            index = load_hnsw_index_if_current(products["product_id"], settings) or build_search_hnsw_index(text_embeddings, settings)
        return cls(products, text_embeddings, settings, image_vectors, image_valid, index)

    def with_settings(self, settings: Settings) -> SimilaritySearcher:
        return SimilaritySearcher(
            self.products, self.text_embeddings, settings, self.image_vectors, self.image_valid, self.retrieval_index
        )

    def find_position(self, product_id: str) -> int:
        if product_id not in self.position_by_product_id:
            raise ProductNotFoundError(product_id)
        return self.position_by_product_id[product_id]

    def check_num_similar(self, num_similar: int) -> None:
        if not 1 <= num_similar <= self.settings.max_num_similar:
            raise ValueError(f"num_similar must be between 1 and {self.settings.max_num_similar}")

    def retrieve_exact(self, position: int, pool_size: int) -> np.ndarray:
        similarity = self.text_embeddings @ self.text_embeddings[position]
        masked = np.where(self.dup_group == self.dup_group[position], -np.inf, similarity)
        pool_size = min(pool_size, len(masked) - 1)
        top = np.argpartition(-masked, pool_size)[:pool_size]
        return top[np.argsort(-masked[top], kind="stable")]

    def retrieve_with_index(self, position: int, pool_size: int) -> np.ndarray:
        margin = int(self.group_sizes[self.dup_group[position]])
        _, ids = self.retrieval_index.search(self.text_embeddings[position:position + 1], pool_size + margin)
        ids = ids[0][ids[0] >= 0]
        return ids[self.dup_group[ids] != self.dup_group[position]][:pool_size]

    def retrieve_candidate_positions(self, position: int) -> np.ndarray:
        pool_size = self.settings.candidate_pool_size
        use_index = self.settings.retrieval_backend == "hnsw" and self.retrieval_index is not None
        top = self.retrieve_with_index(position, pool_size) if use_index else self.retrieve_exact(position, pool_size)
        compatible = select_compatible_gender_age(
            self.products["gender_age"].iloc[position], self.products["gender_age"].iloc[top], self.settings
        )
        return top[compatible.to_numpy()]

    def compute_candidate_image_similarity(self, position: int, candidates: np.ndarray) -> np.ndarray | None:
        if self.image_vectors is None:
            return None
        return compute_image_similarity(
            self.image_vectors[position], self.image_vectors[candidates], bool(self.image_valid[position]), self.image_valid[candidates]
        )

    def collapse_near_duplicate_results(self, ranked: pd.DataFrame) -> pd.DataFrame:
        if not self.settings.collapse_near_duplicates:
            return ranked
        groups = self.dup_group[ranked.index.to_numpy()]
        return ranked[~pd.Series(groups, index=ranked.index).duplicated().to_numpy()]

    def rank_similar_products(self, product_id: str, num_similar: int) -> pd.DataFrame:
        self.check_num_similar(num_similar)
        position = self.find_position(product_id)
        candidates = self.retrieve_candidate_positions(position)
        text_similarity = self.text_embeddings[candidates] @ self.text_embeddings[position]
        image_similarity = self.compute_candidate_image_similarity(position, candidates)
        ranked = score_candidates(self.products, position, candidates, text_similarity, self.settings, image_similarity)
        return self.collapse_near_duplicate_results(ranked).head(num_similar)

    def find_similar_products(self, product_id: str, num_similar: int) -> List[str]:
        ranked = self.rank_similar_products(product_id, num_similar)
        return self.products["product_id"].iloc[ranked.index.to_numpy()].tolist()

    def describe_feature(self, row: pd.Series, name: str) -> dict:
        score, contribution = row[name], row[f"contribution_{name}"]
        return {
            "score": None if pd.isna(score) else round(float(score), 4),
            "contribution": None if pd.isna(contribution) else round(float(contribution), 4),
            "imputed": bool(pd.isna(score) and pd.notna(contribution)),
        }

    def explain_similar_products(self, product_id: str, num_similar: int) -> list[dict]:
        ranked = self.rank_similar_products(product_id, num_similar)
        explanations = []
        for position, row in ranked.iterrows():
            product = self.products.iloc[position]
            explanations.append(
                {
                    "product_id": product["product_id"],
                    "name": product["name"],
                    "similarity": round(float(row["similarity"]), 4),
                    "quality_bonus": round(float(row["quality_bonus"]), 4),
                    "final_score": round(float(row["final_score"]), 4),
                    "features": {name: self.describe_feature(row, name) for name in FEATURE_NAMES},
                }
            )
        return explanations


@lru_cache
def load_default_searcher() -> SimilaritySearcher:
    return SimilaritySearcher.from_artifacts(get_settings())


def find_similar_products(product_id: str, num_similar: int) -> List[str]:
    return load_default_searcher().find_similar_products(product_id, num_similar)
