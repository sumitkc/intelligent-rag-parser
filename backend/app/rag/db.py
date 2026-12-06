"""SQLite connection with the sqlite-vec extension and the RAG schema."""

import sqlite3
from pathlib import Path

import sqlite_vec

from app.core.config import settings


def connect(path: str | Path | None = None, dim: int | None = None) -> sqlite3.Connection:
    """Open the database (creating it if needed), load sqlite-vec, ensure the schema exists."""
    path = str(path or settings.db_path)
    if path != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    conn.execute("PRAGMA foreign_keys = ON")
    init_schema(conn, dim or settings.embedding_dim)
    return conn


def init_schema(conn: sqlite3.Connection, dim: int) -> None:
    conn.executescript(
        f"""
        CREATE TABLE IF NOT EXISTS episodes (
            id           INTEGER PRIMARY KEY,
            title        TEXT NOT NULL,
            source_path  TEXT NOT NULL UNIQUE,
            content_hash TEXT NOT NULL,
            created_at   TEXT NOT NULL DEFAULT (datetime('now'))
        );
        CREATE TABLE IF NOT EXISTS chunks (
            id         INTEGER PRIMARY KEY,
            episode_id INTEGER NOT NULL REFERENCES episodes(id) ON DELETE CASCADE,
            idx        INTEGER NOT NULL,
            start_ts   TEXT NOT NULL,
            end_ts     TEXT NOT NULL,
            text       TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_chunks_episode ON chunks(episode_id);
        -- keyword index; rowid == chunks.id
        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(text);
        -- vector index; rowid == chunks.id
        CREATE VIRTUAL TABLE IF NOT EXISTS vec_chunks USING vec0(embedding float[{dim}]);
        """
    )
    conn.commit()
