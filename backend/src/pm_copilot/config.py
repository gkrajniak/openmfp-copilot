from functools import lru_cache
from pathlib import Path
from typing import Literal, get_args

from pydantic import PositiveInt, PostgresDsn, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

type Effort = Literal["low", "medium", "high", "xhigh", "max"]
type PromptCacheTtl = Literal["5m", "1h"]
type ClaudeModel = Literal[
    "claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5", "claude-fable-5-2"
]
CLAUDE_MODELS: tuple[ClaudeModel, ...] = get_args(ClaudeModel.__value__)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="PM_COPILOT_",
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
    )

    app_name: str = "Platform Mesh Copilot"
    environment: Literal["local", "test", "production"] = "local"
    cors_origins: list[str] = ["http://localhost:5173"]

    anthropic_api_key: SecretStr | None = None
    anthropic_model: ClaudeModel = "claude-haiku-5-5"
    anthropic_effort: Effort = "low"
    prompt_cache_ttl: PromptCacheTtl = "5m"

    voyage_api_key: SecretStr | None = None
    voyage_model: str = "voyage-4"
    rag_top_k: PositiveInt = 14
    conversation_token_budget: PositiveInt = 20_000

    github_token: SecretStr | None = None

    gateway_url: str = "https://pm.127-0-0-1.sslip.io:31000/gateway/api/clusters/{kcp_path}/graphql"
    gateway_ca_file: Path | None = None

    langfuse_public_key: str | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_base_url: str = "http://localhost:3000"

    database_url: PostgresDsn = PostgresDsn(
        "postgresql+asyncpg://copilot:copilot@localhost:5432/pm_copilot"
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
