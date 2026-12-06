from pathlib import Path

import pytest

from app.api.deps import get_db, get_openai_client
from app.rag import db
from app.rag.ingest import ingest_file
from tests.conftest import DIM

KAFKA_EPISODE = """00:01:00 - Host:
Today we talk about Kafka for event streaming.

00:02:00 - Guest:
Kafka lets banks capture every transaction as an event.
"""

CLOUD_EPISODE = """00:01:00 - Host:
Let's discuss cloud cost optimisation.

00:02:00 - Guest:
Rightsizing instances is the first cloud cost win.
"""


@pytest.fixture
def indexed(client, fake_openai, tmp_path: Path):
    """Index two tiny episodes into a temp DB and point the app at it."""
    db_path = tmp_path / "test.db"
    conn = db.connect(db_path, dim=DIM)
    for name, text in [("01_kafka.txt", KAFKA_EPISODE), ("02_cloud.txt", CLOUD_EPISODE)]:
        f = tmp_path / name
        f.write_text(text, encoding="utf-8")
        ingest_file(conn, fake_openai, f)
    conn.close()

    client.app.dependency_overrides[get_openai_client] = lambda: fake_openai
    client.app.dependency_overrides[get_db] = lambda: db.connect(db_path, dim=DIM)
    return fake_openai


def test_ask_streams_grounded_answer(client, indexed):
    messages = [{"role": "user", "content": "What was discussed about Kafka?"}]

    response = client.post("/ask", json={"messages": messages})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert response.text == "The capital is Paris."
    call = indexed.calls[0]
    assert call["stream"] is True
    assert call["messages"][0]["role"] == "system"
    prompt = call["messages"][-1]["content"]
    assert "Kafka" in prompt and "Episode: Kafka" in prompt
    assert "Question: What was discussed about Kafka?" in prompt


def test_ask_includes_chat_history(client, indexed):
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
        {"role": "user", "content": "kafka?"},
    ]

    client.post("/ask", json={"messages": messages})

    sent = indexed.calls[0]["messages"]
    assert [m["role"] for m in sent] == ["system", "user", "assistant", "user"]


def test_ask_with_empty_index_says_so(client, fake_openai, tmp_path):
    client.app.dependency_overrides[get_openai_client] = lambda: fake_openai
    client.app.dependency_overrides[get_db] = lambda: db.connect(tmp_path / "empty.db", dim=DIM)

    response = client.post("/ask", json={"messages": [{"role": "user", "content": "kafka?"}]})

    assert response.status_code == 200
    assert "No podcast transcripts have been indexed" in response.text
    assert fake_openai.calls == []  # no LLM call


def test_ask_result_returns_json_answer(client, indexed):
    response = client.post(
        "/ask/result", json={"messages": [{"role": "user", "content": "Tell me about Kafka"}]}
    )

    assert response.status_code == 200
    assert response.json() == {"answer": "The capital is Paris."}


def test_ask_requires_messages(client, indexed):
    response = client.post("/ask", json={"messages": []})

    assert response.status_code == 422


def test_ask_rejects_trailing_assistant_message(client, indexed):
    response = client.post(
        "/ask", json={"messages": [{"role": "assistant", "content": "hi"}]}
    )

    assert response.status_code == 422


def test_episodes_lists_indexed(client, indexed):
    response = client.get("/episodes")

    assert response.status_code == 200
    assert {e["title"] for e in response.json()} == {"Kafka", "Cloud"}
