"""Batched OpenAI embeddings."""

from openai import OpenAI

from app.core.config import settings


def embed_texts(
    client: OpenAI, texts: list[str], model: str | None = None, batch_size: int = 100
) -> list[list[float]]:
    model = model or settings.embedding_model
    vectors: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        response = client.embeddings.create(model=model, input=texts[i : i + batch_size])
        vectors.extend(item.embedding for item in sorted(response.data, key=lambda d: d.index))
    return vectors
