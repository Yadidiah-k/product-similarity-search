from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class ServiceSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SIM_")

    api_cache_size: int = 4096
    log_level: str = "INFO"
    max_concurrent_searches: int = 32
    search_timeout_seconds: float = 2.0
    retry_after_seconds: int = 1


@lru_cache
def get_service_settings() -> ServiceSettings:
    return ServiceSettings()
