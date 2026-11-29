"""Runtime configuration (12-factor: everything comes from environment variables)."""

from __future__ import annotations

import subprocess
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="TOKENOS_", env_file=".env", extra="ignore")

    # Storage. SQLite is the zero-setup default; docker-compose sets Postgres.
    database_url: str = "sqlite:///./tokenos.db"
    # Queue. Empty -> runs execute in-process (API background task).
    redis_url: str = ""
    queue_name: str = "tokenos:runs"

    # LLM provider.
    default_model: str = "mock"
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    llm_timeout_s: float = 120.0

    # Safety rails.
    max_steps: int = 12
    max_cost_usd_per_run: float = 0.50

    # Telemetry: "none" or "console".
    otel_exporter: str = "none"

    git_commit: str = ""


@lru_cache
def get_settings() -> Settings:
    return Settings()


@lru_cache
def git_commit() -> str:
    configured = get_settings().git_commit
    if configured:
        return configured
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"
