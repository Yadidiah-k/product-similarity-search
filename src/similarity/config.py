"""Central settings.

Every tunable value lives here. Any field can be overridden with an
environment variable prefixed SIM_, e.g. SIM_DATA_PATH=/mnt/data/x.ldjson.
That is how the same Docker image runs locally and on Kubernetes.
"""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SIM_")

    # Paths
    data_path: Path = Path(
        "data/marketing_sample_for_amazon_com-amazon_fashion_products__20200201_20200430__30k_data.ldjson"
    )
    artifacts_dir: Path = Path("artifacts")

    # Cleaning
    # The source uses 999999999 as a "weight unknown" placeholder.
    weight_sentinel: str = "999999999"
    # Weights outside this range (grams) are treated as data errors.
    weight_min_g: float = 1.0
    weight_max_g: float = 10_000.0
    # Brands that carry no information about the product.
    uninformative_brands: tuple[str, ...] = ("generic", "unbranded", "na", "n/a", "none")
    # Bayesian rating prior: a product needs about this many reviews before
    # its own rating outweighs the dataset average.
    rating_prior_strength: float = 10.0
    weight_placeholder_values_g: tuple[float, ...] = (4.54, 9.07)

    code_max_products: int = 3
    embedding_text_column: str = "text"
    text_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_batch_size: int = 64
    text_embeddings_file: str = "text_embeddings.npy"
    text_embeddings_metadata_file: str = "text_embeddings.meta.json"
    label_neighbour_count: int = 20
    label_min_neighbour_agreement: float = 0.8
    label_reliability_bootstrap_resamples: int = 1000
    use_label_reliability: bool = True
    candidate_pool_size: int = 200
    max_num_similar: int = 100
    use_image_feature: bool = True
    retrieval_backend: str = "hnsw"
    hnsw_neighbours_per_node: int = 16
    hnsw_construction_depth: int = 200
    hnsw_search_depth: int = 256
    hnsw_index_file: str = "text_hnsw.index"
    hnsw_metadata_file: str = "text_hnsw.meta.json"
    products_table_file: str = "products_with_images.parquet"
    scoring_mode: str = "weighted"
    missing_value_strategy: str = "pool_mean"
    collapse_near_duplicates: bool = True
    gender_keep_unknown: bool = True

    feature_weight_text: float = 0.40
    feature_weight_image: float = 0.6
    feature_weight_category: float = 0.15
    feature_weight_brand: float = 0.10
    feature_weight_color: float = 0.10
    feature_weight_fabric: float = 0.05
    feature_weight_price: float = 0.15
    feature_weight_weight: float = 0.05

    price_tau: float = 0.5
    weight_tau: float = 0.5
    category_child_score: float = 0.7
    color_family_score: float = 0.5
    quality_bonus_strength: float = 0.05

    near_dup_price_tolerance: float = 0.02
    near_dup_image_veto: bool = True

    api_cache_size: int = 4096
    log_level: str = "INFO"
    log_format: str = "json"
    service_name: str = "product-similarity"
    otel_enabled: bool = False
    otel_metric_export_interval_ms: int = 10_000
    max_concurrent_requests: int = 32
    request_timeout_seconds: float = 2.0
    retry_after_seconds: int = 1


@lru_cache
def get_settings() -> Settings:
    """Cached so the whole app shares one Settings object."""
    return Settings()
