"""Ingest transcripts into SQLite.

Usage (from backend/):  python -m app.rag.ingest [transcripts_dir]
Unchanged files (same content hash) are skipped; changed files are re-ingested.
"""

import hashlib
import sqlite3
import sys
from pathlib import Path

import sqlite_vec
from openai import OpenAI

from app.core.config import settings
from app.rag import db
from app.rag.chunking import TranscriptFormatError, chunk_turns, parse_transcript
from app.rag.embeddings import embed_texts

SUPPORTED = {".txt", ".md"}


def title_from_filename(path: Path) -> str:
    stem = path.stem
    parts = stem.split("_", 1)
    if len(parts) == 2 and parts[0].isdigit():  # drop numeric prefix like "03_"
        stem = parts[1]
    return stem.replace("_", " ").replace("-", " ").strip().title()


def _delete_episode(conn: sqlite3.Connection, episode_id: int) -> None:
    ids = [r[0] for r in conn.execute("SELECT id FROM chunks WHERE episode_id = ?", (episode_id,))]
    for cid in ids:
        conn.execute("DELETE FROM chunks_fts WHERE rowid = ?", (cid,))
        conn.execute("DELETE FROM vec_chunks WHERE rowid = ?", (cid,))
    conn.execute("DELETE FROM episodes WHERE id = ?", (episode_id,))  # chunks cascade


def ingest_file(conn: sqlite3.Connection, client: OpenAI, path: Path) -> str:
    """Ingest one file. Returns 'added', 'updated' or 'skipped'."""
    raw = path.read_text(encoding="utf-8")
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    key = str(path.resolve())

    row = conn.execute(
        "SELECT id, content_hash FROM episodes WHERE source_path = ?", (key,)
    ).fetchone()
    if row and row["content_hash"] == digest:
        return "skipped"

    try:
        title, turns = parse_transcript(raw)
    except TranscriptFormatError as exc:
        raise TranscriptFormatError(f"{path.name}: {exc}") from exc
    chunks = chunk_turns(turns)
    vectors = embed_texts(client, [c.text for c in chunks])  # before touching the DB

    with conn:  # one transaction
        if row:
            _delete_episode(conn, row["id"])
        cur = conn.execute(
            "INSERT INTO episodes (title, source_path, content_hash) VALUES (?, ?, ?)",
            (title or title_from_filename(path), key, digest),
        )
        episode_id = cur.lastrowid
        for idx, (chunk, vec) in enumerate(zip(chunks, vectors)):
            cur = conn.execute(
                "INSERT INTO chunks (episode_id, idx, start_ts, end_ts, text) VALUES (?, ?, ?, ?, ?)",
                (episode_id, idx, chunk.start_ts, chunk.end_ts, chunk.text),
            )
            cid = cur.lastrowid
            conn.execute("INSERT INTO chunks_fts (rowid, text) VALUES (?, ?)", (cid, chunk.text))
            conn.execute(
                "INSERT INTO vec_chunks (rowid, embedding) VALUES (?, ?)",
                (cid, sqlite_vec.serialize_float32(vec)),
            )
    return "updated" if row else "added"


def ingest_dir(conn: sqlite3.Connection, client: OpenAI, directory: Path) -> dict[str, int]:
    stats = {"added": 0, "updated": 0, "skipped": 0, "failed": 0}
    files = sorted(p for p in directory.iterdir() if p.suffix.lower() in SUPPORTED)
    if not files:
        print(f"No .txt/.md transcripts found in {directory}")
    for path in files:
        try:
            result = ingest_file(conn, client, path)
        except (TranscriptFormatError, OSError) as exc:
            print(f"  FAILED  {exc}")
            stats["failed"] += 1
            continue
        stats[result] += 1
        print(f"  {result:<8}{path.name}")
    return stats


def main() -> None:
    directory = Path(sys.argv[1] if len(sys.argv) > 1 else settings.transcripts_dir)
    if not directory.is_dir():
        sys.exit(f"Transcript directory not found: {directory}")
    if not settings.openai_api_key:
        sys.exit("OPENAI_API_KEY is not configured (backend/.env)")
    conn = db.connect()
    print(f"Ingesting {directory} -> {settings.db_path}")
    stats = ingest_dir(conn, OpenAI(api_key=settings.openai_api_key), directory)
    episodes = conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]
    chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    print(f"Done: {stats}. Database now has {episodes} episodes, {chunks} chunks.")


if __name__ == "__main__":
    main()
