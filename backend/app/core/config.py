from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    app_name: str = "AtlasGraph AI"

    app_env: Literal["development", "testing", "production"] = "development"

    app_version: str = "0.1.0"
    debug: bool = False

    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_username: str = "neo4j"
    neo4j_password: SecretStr
    neo4j_database: str = "neo4j"

    groq_api_key: SecretStr
    groq_model: str = "openai/gpt-oss-20b"

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dimension: Literal[384] = 384

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
