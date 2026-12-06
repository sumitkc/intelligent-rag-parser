"""Build the prompt from retrieved chunks and stream the synthesized answer."""

from collections.abc import Iterator

from openai import OpenAI

from app.rag.retriever import Hit

SYSTEM_PROMPT = """You are a research assistant for a library of podcast transcripts.
You are given excerpts retrieved from several episodes. Answer the user's question using ONLY these excerpts.

Write the answer in Markdown:
1. A short overall summary (2-4 sentences) of what was discussed on the topic.
2. "By episode": one bullet per relevant episode, naming the episode in bold and giving the key points, with the timestamp in parentheses, e.g. (00:12:40).
3. "Common themes and differences": where episodes agree, complement or disagree. Skip this section if only one episode is relevant.

Rules: do not invent facts that are not in the excerpts. Ignore excerpts that are not relevant to the question. If the excerpts do not cover the question, say so plainly."""


def build_context(hits: list[Hit]) -> str:
    """Group chunks by episode, in timestamp order, labelled so the model can cite them."""
    episodes: dict[int, list[Hit]] = {}
    for h in hits:
        episodes.setdefault(h.episode_id, []).append(h)
    blocks = []
    for group in episodes.values():
        group.sort(key=lambda h: h.start_ts)
        body = "\n\n".join(f"[{h.start_ts} - {h.end_ts}]\n{h.text}" for h in group)
        blocks.append(f"### Episode: {group[0].episode_title}\n{body}")
    return "\n\n".join(blocks)


def build_messages(history: list[dict], question: str, hits: list[Hit]) -> list[dict]:
    """System prompt + earlier chat turns + the question with the retrieved excerpts."""
    user = f"Transcript excerpts:\n\n{build_context(hits)}\n\n---\nQuestion: {question}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, *history, {"role": "user", "content": user}]


def stream_answer(client: OpenAI, model: str, messages: list[dict]) -> Iterator[str]:
    stream = client.chat.completions.create(model=model, messages=messages, stream=True)
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content
