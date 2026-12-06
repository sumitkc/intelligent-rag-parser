"""Application settings."""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# <repo>/store holds the transcripts and the SQLite vector database.
STORE_DIR = Path(__file__).resolve().parents[3] / "store"


@dataclass(frozen=True)
class Settings:
    app_name: str = "FastAPI Starter"
    version: str = "1.0.0"
    openai_api_key: str | None = field(default_factory=lambda: os.getenv("OPENAI_API_KEY"))
    openai_model: str = field(default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    cors_origins: list[str] = field(
        default_factory=lambda: os.getenv("CORS_ORIGINS", "http://localhost:3000").split(",")
    )
    # RAG settings
    db_path: str = field(default_factory=lambda: os.getenv("DB_PATH", str(STORE_DIR / "podcasts.db")))
    transcripts_dir: str = field(
        default_factory=lambda: os.getenv("TRANSCRIPTS_DIR", str(STORE_DIR / "transcripts"))
    )
    transcribe_model: str = field(
        default_factory=lambda: os.getenv("TRANSCRIBE_MODEL", "gpt-4o-transcribe-diarize")
    )
    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    )
    embedding_dim: int = field(default_factory=lambda: int(os.getenv("EMBEDDING_DIM", "1536")))
    top_k: int = field(default_factory=lambda: int(os.getenv("TOP_K", "24")))
    max_chunks_per_episode: int = field(
        default_factory=lambda: int(os.getenv("MAX_CHUNKS_PER_EPISODE", "4"))
    )


settings = Settings()
