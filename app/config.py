from functools import lru_cache

from pydantic import Field, PostgresDsn, SecretStr
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    anthropic_api_key: SecretStr
    qdrant_host: str = "qdrant"
    qdrant_port: int = Field(default=6333, gt=0, le=65535)
    qdrant_collection_name: str = "turkish_rag"
    postgres_url: PostgresDsn
    chunk_size: int = Field(default=512, gt=0)
    chunk_overlap: int = Field(default=50, ge=0)
    embedding_model: str = "text-embedding-3-small"
    top_k: int = Field(default=4, gt=0)
    app_version: str = "0.1.0"
    anthropic_model: str = "claude-haiku-4-5-20251001"
    ollama_embedding_model: str = "nomic-embed-text"
    ollama_base_url: str = "http://host.docker.internal:11434"
    openai_api_key: SecretStr

    class Config:
        env_file = ".env"
        extra = "ignore"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
