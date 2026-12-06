import pytest

from app.rag.chunking import (
    TranscriptFormatError,
    Turn,
    chunk_turns,
    count_tokens,
    parse_transcript,
)

SAMPLE = """00:01:10 - Host:
Today we are discussing real-time fraud detection.

00:01:30 - Guest:
Banks can use Kafka to capture transaction events.

00:02:00 - Guest:
We can use machine learning models to identify
suspicious transaction patterns.
"""


def test_parse_turns_and_multiline_text():
    title, turns = parse_transcript(SAMPLE)

    assert title is None
    assert [t.speaker for t in turns] == ["Host", "Guest", "Guest"]
    assert turns[0].ts == "00:01:10"
    assert turns[2].text == "We can use machine learning models to identify suspicious transaction patterns."


def test_parse_optional_title():
    title, turns = parse_transcript("Title: Fraud 101\n\n" + SAMPLE)

    assert title == "Fraud 101"
    assert len(turns) == 3


def test_parse_rejects_text_before_first_turn():
    with pytest.raises(TranscriptFormatError, match="line 1"):
        parse_transcript("hello there\n" + SAMPLE)


def test_parse_rejects_empty():
    with pytest.raises(TranscriptFormatError):
        parse_transcript("Title: nothing here\n")


def test_short_transcript_is_one_chunk():
    _, turns = parse_transcript(SAMPLE)

    chunks = chunk_turns(turns)

    assert len(chunks) == 1
    assert chunks[0].start_ts == "00:01:10" and chunks[0].end_ts == "00:02:00"
    assert chunks[0].text.startswith("Host: Today we are discussing")


def test_chunks_respect_size_and_overlap_one_turn():
    turns = [Turn(f"00:{i:02d}:00", "Guest", f"Sentence number {i} about streaming. " * 6) for i in range(12)]

    chunks = chunk_turns(turns, max_tokens=120, overlap_turns=1)

    assert len(chunks) > 1
    assert all(count_tokens(c.text) <= 130 for c in chunks)
    # consecutive chunks share exactly the boundary turn
    for a, b in zip(chunks, chunks[1:]):
        assert a.end_ts == b.start_ts
    # the first chunk starts at the first turn and the last ends at the last turn
    assert chunks[0].start_ts == turns[0].ts and chunks[-1].end_ts == turns[-1].ts


def test_oversized_turn_is_split_on_sentences():
    long_turn = Turn("00:00:10", "Guest", " ".join(f"This is sentence {i}." for i in range(80)))

    chunks = chunk_turns([long_turn], max_tokens=100, overlap_turns=0)

    assert len(chunks) > 1
    assert all(count_tokens(c.text) <= 110 for c in chunks)
