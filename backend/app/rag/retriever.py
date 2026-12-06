"""Hybrid retrieval: vector KNN + FTS5 keyword search, merged with Reciprocal Rank Fusion."""

import re
import sqlite3
from dataclasses import dataclass

import sqlite_vec
from openai import OpenAI

from app.core.config import settings
from app.rag.embeddings import embed_texts

RRF_K = 60
STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with", "is", "are", "was",
    "were", "be", "what", "which", "who", "how", "did", "do", "does", "all", "any", "me", "give",
    "show", "tell", "about", "related", "discussed", "episodes", "episode", "podcast", "podcasts",
    "across", "from", "that", "this", "it", "i", "we", "you", "summary", "summarize",
}


@dataclass
class Hit:
    chunk_id: int
    episode_id: int
    episode_title: str
    start_ts: str
    end_ts: str
    text: str
    score: float = 0.0


def _vector_search(conn: sqlite3.Connection, query_vec: list[float], k: int) -> list[int]:
    rows = conn.execute(
        "SELECT rowid FROM vec_chunks WHERE embedding MATCH ? AND k = ? ORDER BY distance",
        (sqlite_vec.serialize_float32(query_vec), k),
    ).fetchall()
    return [r[0] for r in rows]


def _fts_query(question: str) -> str | None:
    words = [w for w in re.findall(r"[A-Za-z0-9]+", question.lower()) if w not in STOPWORDS]
    return " OR ".join(f'"{w}"' for w in words) if words else None


def _keyword_search(conn: sqlite3.Connection, question: str, k: int) -> list[int]:
    match = _fts_query(question)
    if not match:
        return []
    rows = conn.execute(
        "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY rank LIMIT ?", (match, k)
    ).fetchall()
    return [r[0] for r in rows]


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


def search(
    conn: sqlite3.Connection,
    client: OpenAI,
    question: str,
    top_k: int | None = None,
    per_episode: int | None = None,
    candidates: int = 40,
) -> list[Hit]:
    """Return the best chunks across all episodes, at most `per_episode` from any one episode."""
    top_k = top_k or settings.top_k
    per_episode = per_episode or settings.max_chunks_per_episode

    query_vec = embed_texts(client, [question])[0]
    fused = reciprocal_rank_fusion(
        [_vector_search(conn, query_vec, candidates), _keyword_search(conn, question, candidates)]
    )
    if not fused:
        return []

    ids = [cid for cid, _ in fused]
    rows = conn.execute(
        f"""SELECT c.id, c.episode_id, e.title, c.start_ts, c.end_ts, c.text
            FROM chunks c JOIN episodes e ON e.id = c.episode_id
            WHERE c.id IN ({",".join("?" * len(ids))})""",
        ids,
    ).fetchall()
    by_id = {r["id"]: r for r in rows}

    hits: list[Hit] = []
    taken: dict[int, int] = {}
    for cid, score in fused:
        r = by_id.get(cid)
        if r is None or taken.get(r["episode_id"], 0) >= per_episode:
            continue
        taken[r["episode_id"]] = taken.get(r["episode_id"], 0) + 1
        hits.append(Hit(cid, r["episode_id"], r["title"], r["start_ts"], r["end_ts"], r["text"], score))
        if len(hits) >= top_k:
            break
    return hits
