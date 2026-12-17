import os
import shutil
from functools import lru_cache
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.auth import ApiKeyEntry, parse_api_keys

DEFAULT_WINDOWS_OPENCODE_CLI = (
    Path.home() / "AppData" / "Local" / "Programs" / "ai.opencode.desktop"
    / "resources" / "opencode-cli.exe"
)


class Settings(BaseSettings):
    """Application settings loaded from environment variables and optional .env file."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    ai_provider: Literal["auto", "openrouter", "opencode"] = "auto"

    # OpenRouter settings (cloud / Vercel deployment, supports free :free models & openrouter/free)
    openrouter_api_key: SecretStr | None = None
    openrouter_model: str = "openrouter/free"
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_site_url: str = "http://localhost:8000"
    openrouter_app_name: str = "AI Utilities"
    # Defaults fit inside vercel.json maxDuration (60s): (1 retry + 1 attempt) * 25s + backoff.
    openrouter_max_retries: int = Field(default=1, ge=0, le=10)
    openrouter_timeout_seconds: float = Field(default=25.0, gt=0)

    # OpenCode CLI settings (local desktop/CLI free tier)
    opencode_cli_path: str | None = None
    opencode_model: str = "opencode/deepseek-v4.1-flash-free"
    opencode_standalone: bool = True
    opencode_server_url: str | None = None
    opencode_max_retries: int = Field(default=2, ge=0, le=10)
    opencode_timeout_seconds: float = Field(default=60.0, gt=0)

    # Optional YouTube transcript cloud bypass (recommended on Vercel/cloud hosting)
    supadata_api_key: SecretStr | None = None
    youtube_proxy_url: SecretStr | None = None

    # API key authentication: comma-separated "tenant:secret" entries or bare secrets
    api_keys: SecretStr | None = None

    # Optional Redis-compatible REST backend (Upstash / Vercel KV) for shared rate limits
    upstash_redis_rest_url: str | None = None
    upstash_redis_rest_token: SecretStr | None = None

    max_input_characters: int = Field(default=100_000, ge=100)
    max_upload_bytes: int = Field(default=10 * 1024 * 1024, ge=1024)
    max_download_bytes: int = Field(default=10 * 1024 * 1024, ge=1024)
    extractor_timeout_seconds: float = Field(default=15.0, gt=0)
    environment: str = "development"
    log_level: str = "INFO"
    expose_docs: bool = False
    rate_limit_requests_per_minute: int = Field(default=60, ge=1)
    tenant_token_quota: int = Field(default=1_000_000, ge=1)

    @field_validator("opencode_model", "openrouter_model")
    @classmethod
    def validate_model_non_blank(cls, value: str) -> str:
        """Fail fast if a configured model identifier is empty or whitespace."""
        if not value.strip():
            raise ValueError("Model identifier cannot be blank")
        return value.strip()

    @field_validator("api_keys")
    @classmethod
    def validate_api_keys(cls, value: SecretStr | None) -> SecretStr | None:
        """Validate API key syntax eagerly so malformed keys fail at startup."""
        raw = value.get_secret_value() if value is not None else None
        parse_api_keys(raw)
        return value

    @model_validator(mode="after")
    def validate_redis_configuration(self) -> Self:
        """Require Upstash URL and token to be configured together."""
        url = (self.upstash_redis_rest_url or "").strip()
        token = (
            self.upstash_redis_rest_token.get_secret_value().strip()
            if self.upstash_redis_rest_token is not None
            else ""
        )
        if bool(url) != bool(token):
            raise ValueError(
                "UPSTASH_REDIS_REST_URL and UPSTASH_REDIS_REST_TOKEN must be configured together"
            )
        return self

    @property
    def api_key_entries(self) -> tuple[ApiKeyEntry, ...]:
        """Return parsed API key entries (empty when authentication is disabled)."""
        raw = self.api_keys.get_secret_value() if self.api_keys is not None else None
        return parse_api_keys(raw)

    @property
    def auth_enabled(self) -> bool:
        """Return True when at least one API key is configured."""
        return bool(self.api_key_entries)

    @property
    def redis_url(self) -> str | None:
        """Return the trimmed Upstash REST URL when configured."""
        stripped = (self.upstash_redis_rest_url or "").strip()
        return stripped or None

    @property
    def redis_token(self) -> str | None:
        """Return the trimmed Upstash REST token when configured."""
        if self.upstash_redis_rest_token is None:
            return None
        stripped = self.upstash_redis_rest_token.get_secret_value().strip()
        return stripped or None

    @property
    def active_provider(self) -> Literal["openrouter", "opencode"]:
        """Select OpenRouter automatically when an API key is configured or running on Vercel."""
        if self.ai_provider != "auto":
            return self.ai_provider
        if self.openrouter_api_key is not None:
            key = self.openrouter_api_key.get_secret_value().strip()
            if key and key != "your-openrouter-api-key-here":
                return "openrouter"
        if os.environ.get("VERCEL"):
            return "openrouter"
        return "opencode"

    @property
    def active_model(self) -> str:
        """Return the model ID for the active provider."""
        if self.active_provider == "openrouter":
            return self.openrouter_model
        return self.opencode_model

    def validate_runtime(self) -> None:
        """Reject insecure production startup unless API keys are configured."""
        if self.environment.strip().lower() == "production" and not self.auth_enabled:
            raise ValueError(
                "API_KEYS must be configured when ENVIRONMENT=production; set API_KEYS "
                "or use ENVIRONMENT=development for local runs"
            )

    def require_openrouter_api_key(self) -> str:
        """Return a non-blank OpenRouter API key or raise ValueError."""
        if self.openrouter_api_key is None:
            raise ValueError("OPENROUTER_API_KEY is required when AI_PROVIDER=openrouter")
        key = self.openrouter_api_key.get_secret_value().strip()
        if not key or key == "your-openrouter-api-key-here":
            raise ValueError("OPENROUTER_API_KEY is required when AI_PROVIDER=openrouter")
        return key

    def resolve_opencode_cli(self) -> str:
        """Locate the OpenCode CLI executable or raise ValueError if missing."""
        if self.opencode_cli_path is not None and self.opencode_cli_path.strip():
            configured = self.opencode_cli_path.strip()
            if Path(configured).is_file():
                return configured
            resolved_configured = shutil.which(configured)
            if resolved_configured is not None:
                return resolved_configured
            raise ValueError(
                f"Configured OPENCODE_CLI_PATH does not exist: {configured}"
            )

        for binary in ("opencode", "opencode-cli"):
            resolved = shutil.which(binary)
            if resolved is not None:
                return resolved

        if DEFAULT_WINDOWS_OPENCODE_CLI.is_file():
            return str(DEFAULT_WINDOWS_OPENCODE_CLI)

        raise ValueError(
            "OpenCode CLI not found; install OpenCode or set OPENCODE_CLI_PATH"
        )


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings, validating environment on first access."""
    return Settings()
