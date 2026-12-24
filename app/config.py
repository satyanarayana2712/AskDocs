"""Application configuration using Pydantic Settings."""
import os
from functools import lru_cache
from typing import List, Optional
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    APP_NAME: str = "AskDoc"
    APP_VERSION: str = "0.1.0"
    DEBUG: bool = True
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    CORS_ORIGINS: str = "*"  # Comma-separated origins, e.g. "https://myapp.streamlit.app"

    # Database (Render / cloud providers supply DATABASE_URL; localhost uses POSTGRES_*)
    DATABASE_URL: Optional[str] = None
    POSTGRES_SERVER: str = "localhost"
    POSTGRES_PORT: int = 5432
    POSTGRES_USER: str = "postgres"
    POSTGRES_PASSWORD: str = "postgres"
    POSTGRES_DB: str = "askdoc"

    def _normalized_db_url(self) -> str:
        if self.DATABASE_URL:
            url = self.DATABASE_URL.strip()
            if url.startswith("postgres://"):
                url = "postgresql://" + url[len("postgres://") :]
            elif url.startswith("postgresql+asyncpg://"):
                url = "postgresql://" + url[len("postgresql+asyncpg://") :]
            elif url.startswith("postgresql+psycopg2://"):
                url = "postgresql://" + url[len("postgresql+psycopg2://") :]
            return url
        return (
            f"postgresql://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}"
            f"@{self.POSTGRES_SERVER}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
        )

    @property
    def DATABASE_URL_SYNC(self) -> str:
        return self._normalized_db_url()

    @property
    def DATABASE_URL_ASYNC(self) -> str:
        raw = self._normalized_db_url()
        parsed = urlparse(raw)
        # asyncpg expects ?ssl=... instead of psycopg2's ?sslmode=...
        query_items = []
        for k, v in parse_qsl(parsed.query, keep_blank_values=True):
            if k == "sslmode":
                query_items.append(("ssl", v))
            else:
                query_items.append((k, v))
        rebuilt = parsed._replace(
            scheme="postgresql+asyncpg",
            query=urlencode(query_items),
        )
        return urlunparse(rebuilt)

    @property
    def cors_origins_list(self) -> List[str]:
        origins = [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]
        return origins or ["*"]

    DB_ECHO: bool = False

    # LLM routing: "auto" (localhost -> Ollama, cloud -> Gemini), "ollama", or "gemini"
    LLM_PROVIDER: str = "auto"

    # Ollama (Local LLM)
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "gemma4:latest"
    OLLAMA_TIMEOUT: int = 60

    # Gemini API (Cloud LLM)
    GEMINI_API_KEY: Optional[str] = None
    GEMINI_MODEL: str = "gemini-3.5-flash-lite"
    GEMINI_FALLBACK_MODELS: str = "gemini-3.1-flash-lite,gemini-4-hydrogen"
    GEMINI_TIMEOUT: int = 20

    @property
    def gemini_model_chain(self) -> List[str]:
        """Ordered unique list of Gemini models to try (primary + fallbacks)."""
        models = [self.GEMINI_MODEL.strip()]
        for m in self.GEMINI_FALLBACK_MODELS.split(","):
            m = m.strip()
            if m and m not in models:
                models.append(m)
        return [m for m in models if m]

    @property
    def is_cloud_environment(self) -> bool:
        """Return True when running on a cloud host rather than a local machine."""
        cloud_markers = (
            "RENDER",
            "RAILWAY_ENVIRONMENT",
            "FLY_APP_NAME",
            "DYNO",
            "K_SERVICE",
            "STREAMLIT_SHARING_MODE",
        )
        if any(os.getenv(var) for var in cloud_markers):
            return True

        ollama_host = (urlparse(self.OLLAMA_BASE_URL).hostname or "").lower()
        local_hosts = {"localhost", "127.0.0.1", "::1", "0.0.0.0", "host.docker.internal", "ollama"}
        return bool(ollama_host and ollama_host not in local_hosts)

    @property
    def active_llm_provider(self) -> str:
        """Resolve which LLM provider should be tried first."""
        explicit = self.LLM_PROVIDER.strip().lower()
        if explicit in ("ollama", "gemini"):
            return explicit
        if self.is_cloud_environment:
            return "gemini" if self.GEMINI_API_KEY else "ollama"
        return "ollama"

    # SQL Generation
    SQL_MAX_RETRIES: int = 1
    QUERY_TIMEOUT: int = 30

    # Ingestion
    MAX_FILE_SIZE_MB: int = 50
    ALLOWED_EXTENSIONS: List[str] = ["csv", "json"]
    PROFILING_SAMPLE_SIZE: int = 10000

    # Anomaly Detection
    ANOMALY_CONTAMINATION: float = 0.05
    ANOMALY_N_ESTIMATORS: int = 100

    # Quality Scoring
    MAX_QUALITY_SCORE: int = 100
    NULL_RATE_PENALTY_WEIGHT: float = 30.0
    REPAIR_PENALTY_WEIGHT: float = 20.0
    QUARANTINE_PENALTY_WEIGHT: float = 30.0
    DRIFT_PENALTY_WEIGHT: float = 20.0

    # Trust Scoring
    TRUST_THRESHOLD_HIGH: int = 80
    TRUST_THRESHOLD_MEDIUM: int = 50

    # Logging
    LOG_LEVEL: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()


settings = get_settings()