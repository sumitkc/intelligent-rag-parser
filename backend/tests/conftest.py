from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.main import create_app

DIM = 8
# Each dimension "lights up" when the text mentions one of these topics.
TOPICS = ["kafka", "fraud", "model", "cloud", "privacy", "healthcare", "cost", "security"]


def fake_vector(text: str) -> list[float]:
    lower = text.lower()
    vec = [1.0 if t in lower else 0.0 for t in TOPICS]
    return vec if any(vec) else [0.1] * DIM


class FakeEmbeddings:
    def create(self, model, input):
        data = [SimpleNamespace(index=i, embedding=fake_vector(t)) for i, t in enumerate(input)]
        return SimpleNamespace(data=data)


class FakeOpenAI:
    """Stands in for the OpenAI client: deterministic embeddings and a canned chat reply."""

    def __init__(self, chunks=("The capital ", "is Paris.")):
        self.calls = []
        self._chunks = chunks
        self.embeddings = FakeEmbeddings()
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if kwargs.get("stream"):
            return iter(
                [
                    SimpleNamespace(choices=[]),  # e.g. usage-only chunk
                    SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=None))]),
                    *[
                        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=c))])
                        for c in self._chunks
                    ],
                ]
            )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="".join(self._chunks)))],
            usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=500, total_tokens=1500),
        )


@pytest.fixture
def fake_openai():
    return FakeOpenAI()


@pytest.fixture
def client():
    with TestClient(create_app()) as test_client:
        yield test_client
