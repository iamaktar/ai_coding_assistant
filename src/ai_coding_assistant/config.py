"""Application configuration validated with Pydantic Settings."""

from __future__ import annotations

import logging
from pathlib import Path
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or a .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: str = Field(default="", description="Google Gemini API key.")
    gemini_model: str = Field(default="gemini-2.5-flash", description="Chat model name.")
    embedding_model: str = Field(
        default="gemini-embedding-001", description="Embedding model name."
    )
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)

    workspace_root: Path = Field(default=Path("."), description="Target repository root.")
    chroma_persist_dir: Path = Field(
        default=Path(".ai_assistant_db"), description="Directory for ChromaDB persistence."
    )

    top_k_results: int = Field(default=6, ge=1, le=30)
    max_context_tokens: int = Field(default=12000, ge=1000, le=200000)
    max_file_size_kb: int = Field(default=512, ge=1, le=10240)
    max_retries: int = Field(default=3, ge=1, le=10)
    log_level: str = Field(default="INFO")

    @field_validator("workspace_root", "chroma_persist_dir", mode="after")
    @classmethod
    def resolve_path(cls, value: Path) -> Path:
        """Resolve configured filesystem paths to absolute paths."""
        return value.expanduser().resolve()

    @property
    def max_file_size_bytes(self) -> int:
        """Return maximum indexable file size in bytes."""
        return self.max_file_size_kb * 1024

    def require_api_key(self) -> str:
        """Validate that an API key is configured before making live LLM calls."""
        if not self.gemini_api_key or self.gemini_api_key == "your_gemini_api_key_here":
            raise ValueError(
                "GEMINI_API_KEY is missing. Set it in your .env file or environment."
            )
        return self.gemini_api_key


def configure_logging(level: str = "INFO") -> None:
    """Configure structured root logging."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )