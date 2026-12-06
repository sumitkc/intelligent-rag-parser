import sqlite3
from collections.abc import Iterator
from functools import lru_cache

from fastapi import HTTPException
from openai import OpenAI

from app.core.config import settings
from app.rag import db


@lru_cache
def get_openai_client() -> OpenAI:
    if not settings.openai_api_key:
        raise HTTPException(status_code=503, detail="OPENAI_API_KEY is not configured")
    return OpenAI(api_key=settings.openai_api_key)


def get_db() -> Iterator[sqlite3.Connection]:
    """One SQLite connection per request (with sqlite-vec loaded)."""
    conn = db.connect()
    try:
        yield conn
    finally:
        conn.close()
