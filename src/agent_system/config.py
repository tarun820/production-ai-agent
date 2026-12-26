"""Runtime configuration contract backed by Pydantic Settings."""

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings validated at startup via Pydantic."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Service Edge
    app_env: Literal["development", "test", "production"] = "development"
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    log_level: str = "INFO"

    # Durable Data (Postgres + pgvector)
    database_url: str = "postgresql://agent:agentpass@localhost:5432/agent_db"
    embedding_provider: Literal["auto", "litellm", "local"] = "auto"
    embedding_dim: int = Field(default=384, ge=64, le=3072)

    # Fast State (Redis)
    redis_url: str = "redis://localhost:6379/0"
    cache_ttl_seconds: int = Field(default=300, ge=1, le=86400)
    rate_limit_requests: int = Field(default=30, ge=1, le=10000)
    rate_limit_window_seconds: int = Field(default=60, ge=1, le=3600)
    session_ttl_seconds: int = Field(default=3600, ge=60, le=604800)

    # Model Access (LiteLLM Governed Path)
    llm_mode: Literal["auto", "live", "demo"] = "auto"
    default_model_route: Literal["fast", "balanced", "reasoning"] = "balanced"
    primary_openai_model: str = "gpt-4o-mini"
    fallback_anthropic_model: str = "claude-3-5-haiku-latest"
    other_provider_model: str = "openrouter/meta-llama/llama-3.3-70b-instruct"
    max_retries: int = Field(default=2, ge=0, le=5)
    session_budget_usd: float = Field(default=1.00, ge=0.01)
    daily_budget_usd: float = Field(default=10.00, ge=0.01)

    openai_api_key: str | None = None
    anthropic_api_key: str | None = None
    openrouter_api_key: str | None = None
    gemini_api_key: str | None = None

    # Observability (Out-of-band Langfuse / Opik)
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_host: str = "https://cloud.langfuse.com"
    opik_api_key: str | None = None
    opik_workspace: str | None = None
    opik_project_name: str = "production-ai-agent"

    def available_providers(self) -> list[str]:
        """Return configured live LLM provider names."""
        providers: list[str] = []
        if self.openai_api_key:
            providers.append("openai")
        if self.anthropic_api_key:
            providers.append("anthropic")
        if self.openrouter_api_key or self.gemini_api_key:
            providers.append("other")
        return providers

    def has_live_llm_keys(self) -> bool:
        """Check whether any external LLM API key is configured."""
        return len(self.available_providers()) > 0


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
