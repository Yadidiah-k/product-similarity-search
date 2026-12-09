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


@lru_cache
def get_settings() -> Settings:
    return Settings()
