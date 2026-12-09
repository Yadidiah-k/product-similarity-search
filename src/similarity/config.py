from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SIM_")

    data_path: Path = Path(
        "data/marketing_sample_for_amazon_com-amazon_fashion_products__20200201_20200430__30k_data.ldjson"
    )
    artifacts_dir: Path = Path("artifacts")
    products_file: str = "products.parquet"

    weight_sentinel: str = "999999999"
    weight_placeholder_values_g: tuple[float, ...] = (4.54, 9.07)
    weight_min_g: float = 1.0
    weight_max_g: float = 10_000.0
    uninformative_brands: tuple[str, ...] = ("generic", "unbranded", "na", "n/a", "none")
    rating_prior_strength: float = 10.0
    browsenode_fill_min_share: float = 0.5
    duplicate_price_tolerance: float = 0.02
    duplicate_requires_same_photo: bool = True

    text_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_text_column: str = "text"
    embedding_batch_size: int = 64
    text_embeddings_file: str = "text_embeddings.npy"
    text_embeddings_description_file: str = "text_embeddings.json"

    image_model_name: str = "clip-ViT-B-32"
    image_vector_dimensions: int = 512
    image_batch_size: int = 32
    image_download_batch: int = 500
    image_manifest_file: str = "image_manifest.csv"
    image_vectors_file: str = "image_embeddings.npy"
    photo_download_workers: int = 16
    photo_timeout_seconds: float = 15.0
    photo_download_retries: int = 2
    photo_retry_wait_seconds: float = 1.0

    hnsw_links_per_node: int = 16
    hnsw_build_search_width: int = 200
    hnsw_query_search_width: int = 256
    text_index_file: str = "text_hnsw.index"
    text_index_description_file: str = "text_hnsw.json"

    candidate_pool_size: int = 200
    max_candidate_pool_size: int = 800
    max_similar_products: int = 50

    use_image_feature: bool = True
    closeness_zero_at_ratio: float = 4.0
    attribute_importance_path: Path = Path("models/attribute_importance.json")
    importance_strength: float = 0.5
    rank_fusion_k: int = 60
    fusion_weight_text: float = 1.0
    fusion_weight_image: float = 1.0
    fusion_weight_attributes: float = 1.0


@lru_cache
def get_settings() -> Settings:
    return Settings()
