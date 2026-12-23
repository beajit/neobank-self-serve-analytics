"""Runtime settings, read from environment variables (see .env.example)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_MODELS = {
    "anthropic": "claude-sonnet-5-6",
    "openai": "gpt-4o-mini",
    "azure_openai": "gpt-4o-mini",  # Azure: this is the *deployment* name
}


def _load_dotenv() -> None:
    """Load a local .env if python-dotenv is installed. Optional convenience only."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv()


@dataclass(frozen=True)
class Settings:
    db_path: Path
    provider: str
    model: str
    max_rows: int = 500
    max_retries: int = 2
    query_timeout_s: float = 5.0
    top_k_context: int = 4


def get_settings() -> Settings:
    _load_dotenv()
    provider = os.getenv("NBAGENT_PROVIDER", "anthropic").lower()
    return Settings(
        db_path=Path(os.getenv("NBAGENT_DB_PATH", "data/neobank.db")),
        provider=provider,
        model=os.getenv("NBAGENT_MODEL", DEFAULT_MODELS.get(provider, "")),
        max_rows=int(os.getenv("NBAGENT_MAX_ROWS", "500")),
        max_retries=int(os.getenv("NBAGENT_MAX_RETRIES", "2")),
        query_timeout_s=float(os.getenv("NBAGENT_QUERY_TIMEOUT_S", "5")),
        top_k_context=int(os.getenv("NBAGENT_TOP_K", "4")),
    )
