from uuid import uuid4

from backend.clients.search.schemas import FoundChunk
from backend.rag.prompt import build_prompt


def test_sources_are_numbered_and_question_is_last() -> None:
    chunks = [
        FoundChunk(chunk_id=uuid4(), document_id=uuid4(), title=title, page=1, score=0.9, text=text)
        for title, text in [("BERT", "We mask 15%."), ("T5", "We mask spans.")]
    ]

    prompt = build_prompt("What is masked?", chunks)

    assert prompt == (
        '<source id="1">\nTitle: BERT\n\nWe mask 15%.\n</source>\n\n'
        '<source id="2">\nTitle: T5\n\nWe mask spans.\n</source>\n\n'
        "Question: What is masked?"
    )
