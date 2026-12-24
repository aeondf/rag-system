import json
from typing import Any
from uuid import uuid4

import pytest
from fakes import FakeLLMGateway, FakeSearch
from fastapi.testclient import TestClient

from backend.clients.llm_gateway.errors import LLMGatewayError
from backend.clients.search.schemas import FoundChunk
from backend.rag.citations import cited_numbers
from backend.rag.prompt import SYSTEM_PROMPT, build_prompt


def chunk(title: str, page: int) -> FoundChunk:
    return FoundChunk(
        chunk_id=uuid4(), document_id=uuid4(), title=title, page=page, score=0.9, text=title
    )


def request_body() -> dict[str, Any]:
    return {"question": "How many tokens are masked?", "collection_ids": [str(uuid4())]}


def test_answer_with_citations(
    client: TestClient, search: FakeSearch, llm_gateway: FakeLLMGateway
) -> None:
    search.chunks = [chunk("BERT", 4), chunk("T5", 7), chunk("GPT", 2)]
    search.reranked = False
    llm_gateway.text = "15% [3], T5 masks spans [1]."

    response = client.post("/v1/rag/answer", json=request_body())

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "15% [3], T5 masks spans [1]."
    assert [(c["number"], c["title"], c["page"]) for c in body["citations"]] == [
        (3, "GPT", 2),
        (1, "BERT", 4),
    ]
    assert body["reranked"] is False
    assert body["usage"] == {"input_tokens": 100, "output_tokens": 5}
    prompt = build_prompt("How many tokens are masked?", search.chunks)
    assert llm_gateway.calls == [("deepseek/deepseek-flash", SYSTEM_PROMPT, prompt)]


def test_generation_error_hides_details(client: TestClient, llm_gateway: FakeLLMGateway) -> None:
    llm_gateway.error = LLMGatewayError("llm-gateway returned 502: secret")

    response = client.post("/v1/rag/answer", json=request_body())

    assert response.status_code == 502
    assert response.json() == {"detail": "Answer generation is unavailable"}


def read_events(body: str) -> list[tuple[str, dict[str, Any]]]:
    events = []
    for block in body.removesuffix("\n\n").split("\n\n"):
        event, data = block.split("\n")
        events.append((event.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return events


def test_stream_sends_text_then_citations(
    client: TestClient, search: FakeSearch, llm_gateway: FakeLLMGateway
) -> None:
    search.chunks = [chunk("BERT", 4), chunk("T5", 7)]
    llm_gateway.deltas = ["Spans [", "2", "]."]  # номер источника разрезан на кусочки

    response = client.post("/v1/rag/answer/stream", json=request_body())

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    *deltas, (last, done) = read_events(response.text)
    assert deltas == [("delta", {"text": text}) for text in ["Spans [", "2", "]."]]
    assert last == "done"
    assert [(c["number"], c["title"], c["page"]) for c in done["citations"]] == [(2, "T5", 7)]
    assert done["reranked"] is True
    assert done["usage"] == {"input_tokens": 100, "output_tokens": 5}


def test_stream_failure_before_text_is_502(client: TestClient, llm_gateway: FakeLLMGateway) -> None:
    llm_gateway.error = LLMGatewayError("llm-gateway returned 502: secret")

    response = client.post("/v1/rag/answer/stream", json=request_body())

    assert response.status_code == 502
    assert response.json() == {"detail": "Answer generation is unavailable"}


def test_stream_failure_in_the_middle_is_error_event(
    client: TestClient, llm_gateway: FakeLLMGateway
) -> None:
    llm_gateway.deltas = ["Spans"]
    llm_gateway.error = LLMGatewayError("llm-gateway stream failed: secret")

    response = client.post("/v1/rag/answer/stream", json=request_body())

    assert response.status_code == 200
    assert read_events(response.text) == [
        ("delta", {"text": "Spans"}),
        ("error", {"detail": "Answer generation is unavailable"}),
    ]


@pytest.mark.parametrize(
    ("answer", "numbers"),
    [
        ("A [2]. B [1][2].", [2, 1]),
        ("Made up [0] and [7].", []),
        ("The [MASK] token.", []),
    ],
)
def test_cited_numbers(answer: str, numbers: list[int]) -> None:
    assert cited_numbers(answer, sources_count=3) == numbers
