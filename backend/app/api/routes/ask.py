import sqlite3

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from openai import OpenAI, OpenAIError

from app.api.deps import get_db, get_openai_client
from app.core.config import settings
from app.rag.answer import build_messages, stream_answer
from app.rag.retriever import search
from app.schemas.chat import AskRequest, AskResult

router = APIRouter(tags=["ask"])

NO_DATA_MESSAGE = (
    "No podcast transcripts have been indexed yet. "
    "Add transcripts to store/transcripts and run `python -m app.rag.ingest` from the backend folder."
)


def _prepare(body: AskRequest, client: OpenAI, conn: sqlite3.Connection) -> list[dict] | None:
    """Retrieve relevant chunks for the latest user message and build the LLM messages.

    Returns None when nothing has been indexed.
    """
    if body.messages[-1].role != "user":
        raise HTTPException(status_code=422, detail="The last message must be from the user")
    question = body.messages[-1].content
    history = [m.model_dump() for m in body.messages[:-1]]
    try:
        hits = search(conn, client, question)
    except OpenAIError as exc:
        raise HTTPException(status_code=502, detail=f"OpenAI request failed: {exc}") from exc
    if not hits:
        return None
    return build_messages(history, question, hits)


@router.post("/ask/result", response_model=AskResult)
def ask_result(
    body: AskRequest,
    client: OpenAI = Depends(get_openai_client),
    conn: sqlite3.Connection = Depends(get_db),
):
    """Return the answer (grounded in the transcripts) as JSON."""
    messages = _prepare(body, client, conn)
    if messages is None:
        return AskResult(answer=NO_DATA_MESSAGE)
    try:
        response = client.chat.completions.create(model=settings.openai_model, messages=messages)
    except OpenAIError as exc:
        raise HTTPException(status_code=502, detail=f"OpenAI request failed: {exc}") from exc

    return AskResult(answer=response.choices[0].message.content or "")


@router.post("/ask")
def ask(
    body: AskRequest,
    client: OpenAI = Depends(get_openai_client),
    conn: sqlite3.Connection = Depends(get_db),
):
    """Search all transcripts and stream a cross-episode summary as plain text."""
    messages = _prepare(body, client, conn)
    if messages is None:
        return StreamingResponse(iter([NO_DATA_MESSAGE]), media_type="text/plain; charset=utf-8")

    def token_stream():
        try:
            yield from stream_answer(client, settings.openai_model, messages)
        except OpenAIError as exc:
            yield f"\n\n[Error: OpenAI request failed: {exc}]"

    return StreamingResponse(token_stream(), media_type="text/plain; charset=utf-8")
