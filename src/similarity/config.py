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


@lru_cache
def get_settings() -> Settings:
    """Cached so the whole app shares one Settings object."""
    return Settings()
