"""Application configuration loaded from environment / ``.env``.

Every tunable in HERALD lives here. No module hardcodes a model name, URL,
threshold, or API key — they are all injected via :class:`Settings`, which is
constructed once at process start and passed down through dependency injection.
"""

from __future__ import annotations

from enum import StrEnum
from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Environment(StrEnum):
    """Runtime environment; controls logging renderer and cache behaviour."""

    DEVELOPMENT = "development"
    PRODUCTION = "production"


class Settings(BaseSettings):
    """Typed application settings sourced from ``HERALD_*`` env vars.

    Attributes are grouped by subsystem. Secrets use :class:`~pydantic.SecretStr`
    so they are never accidentally logged or serialised in an audit record.
    """

    model_config = SettingsConfigDict(
        env_prefix="HERALD_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Runtime ---
    env: Environment = Environment.DEVELOPMENT
    log_level: str = "INFO"

    # --- LLM provider (Anthropic) ---
    anthropic_api_key: SecretStr = SecretStr("")
    synthesis_model: str = "claude-opus-4-8"
    planner_model: str = "claude-sonnet-5"
    llm_max_tokens: int = 4096

    # --- Embeddings (OpenAI) ---
    openai_api_key: SecretStr = SecretStr("")
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1536

    # --- Cross-encoder reranker (local) ---
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # --- EDGAR ---
    edgar_user_agent: str = "HERALD research arnavkamath2802@gmail.com"
    edgar_base_url: str = "https://data.sec.gov"
    edgar_rate_limit_per_sec: float = 10.0

    # --- Vector store ---
    chroma_host: str = "localhost"
    chroma_port: int = 8001
    chroma_collection: str = "herald_chunks"

    # --- Redis ---
    redis_url: str = "redis://localhost:6379/0"

    # --- Persistent SQLite caches ---
    sqlite_path: str = "data/cache/herald.db"

    # --- Retrieval tuning ---
    bm25_top_k: int = 20
    dense_top_k: int = 20
    rerank_top_k: int = 8
    rrf_k: int = 60

    # --- Verification thresholds ---
    verify_pass_threshold: float = Field(default=0.01, gt=0, lt=1)
    verify_approx_threshold: float = Field(default=0.05, gt=0, lt=1)
    verify_max_retries: int = Field(default=2, ge=0)

    # --- Circuit breaker ---
    cb_failure_threshold: int = 5
    cb_timeout_seconds: float = 60.0
    cb_p95_latency_seconds: float = 30.0

    @property
    def is_production(self) -> bool:
        """Whether the process is running in production mode."""
        return self.env is Environment.PRODUCTION


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide :class:`Settings` singleton.

    Cached so repeated calls are cheap and every component observes the same
    configuration. Tests may clear the cache via ``get_settings.cache_clear()``.
    """
    return Settings()
