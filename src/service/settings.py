from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class ServiceSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SIM_")

    api_cache_size: int = 4096
    log_level: str = "INFO"


@lru_cache
def get_service_settings() -> ServiceSettings:
    return ServiceSettings()
