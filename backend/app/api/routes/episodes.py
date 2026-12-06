import sqlite3

from fastapi import APIRouter, Depends

from app.api.deps import get_db

router = APIRouter(tags=["episodes"])


@router.get("/episodes")
def list_episodes(conn: sqlite3.Connection = Depends(get_db)):
    """List the indexed episodes with their chunk counts."""
    rows = conn.execute(
        """SELECT e.id, e.title, e.created_at, COUNT(c.id) AS chunks
           FROM episodes e LEFT JOIN chunks c ON c.episode_id = e.id
           GROUP BY e.id ORDER BY e.title"""
    ).fetchall()
    return [dict(r) for r in rows]
