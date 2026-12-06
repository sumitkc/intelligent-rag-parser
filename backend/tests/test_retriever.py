from app.rag import db
from app.rag.ingest import ingest_file, title_from_filename
from app.rag.retriever import reciprocal_rank_fusion, search
from tests.conftest import DIM, FakeOpenAI


def write(tmp_path, name, body):
    path = tmp_path / name
    path.write_text(body, encoding="utf-8")
    return path


def episode(topic_line: str, n_turns: int = 1) -> str:
    return "\n".join(
        f"00:0{i}:00 - Guest:\n{topic_line} (point {i})\n" for i in range(1, n_turns + 1)
    )


def test_rrf_rewards_items_ranked_high_in_both_lists():
    fused = reciprocal_rank_fusion([[1, 2, 3], [3, 1, 4]])

    order = [cid for cid, _ in fused]
    assert order[:2] == [1, 3]
    assert set(order) == {1, 2, 3, 4}


def test_title_from_filename():
    from pathlib import Path

    assert title_from_filename(Path("03_real_time_fraud_detection.txt")) == "Real Time Fraud Detection"


def test_ingest_is_idempotent_and_updates_changed_files(tmp_path):
    conn = db.connect(":memory:", dim=DIM)
    client = FakeOpenAI()
    f = write(tmp_path, "01_kafka.txt", episode("Kafka streams events."))

    assert ingest_file(conn, client, f) == "added"
    assert ingest_file(conn, client, f) == "skipped"
    f.write_text(episode("Kafka streams events, now with more detail."), encoding="utf-8")
    assert ingest_file(conn, client, f) == "updated"

    assert conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0] == 1
    chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    assert conn.execute("SELECT COUNT(*) FROM vec_chunks").fetchone()[0] == chunks
    assert conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0] == chunks


def test_search_finds_matching_episodes_across_files(tmp_path):
    conn = db.connect(":memory:", dim=DIM)
    client = FakeOpenAI()
    for name, line in [
        ("01_a.txt", "Kafka powers our event pipeline."),
        ("02_b.txt", "We run Kafka for fraud alerts."),
        ("03_c.txt", "Cloud cost savings through rightsizing."),
    ]:
        ingest_file(conn, client, write(tmp_path, name, episode(line)))

    hits = search(conn, client, "What was discussed about Kafka?", top_k=2)

    assert {h.episode_title for h in hits} == {"A", "B"}


def test_search_caps_chunks_per_episode(tmp_path):
    conn = db.connect(":memory:", dim=DIM)
    client = FakeOpenAI()
    # one episode with many kafka-heavy chunks, another with one
    long_ep = "\n".join(
        f"00:{i:02d}:00 - Guest:\n" + ("Kafka kafka kafka topic partition broker. " * 40) + "\n"
        for i in range(1, 9)
    )
    ingest_file(conn, client, write(tmp_path, "01_long.txt", long_ep))
    ingest_file(conn, client, write(tmp_path, "02_short.txt", episode("Kafka in brief.")))

    hits = search(conn, client, "kafka", top_k=10, per_episode=2)

    per_episode = {}
    for h in hits:
        per_episode[h.episode_title] = per_episode.get(h.episode_title, 0) + 1
    assert max(per_episode.values()) <= 2
    assert "Short" in per_episode


def test_search_on_empty_db_returns_nothing():
    conn = db.connect(":memory:", dim=DIM)

    assert search(conn, FakeOpenAI(), "anything") == []
