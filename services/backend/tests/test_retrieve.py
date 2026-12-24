from uuid import uuid4

from fakes import FakeSearch
from fastapi.testclient import TestClient

from backend.clients.search.errors import SearchError
from backend.clients.search.schemas import FoundChunk


def test_returns_chunks_from_search(client: TestClient, search: FakeSearch) -> None:
    collection_id = uuid4()
    chunk = FoundChunk(
        chunk_id=uuid4(), document_id=uuid4(), title="BERT", page=3, score=0.9, text="15%"
    )
    search.chunks = [chunk]

    response = client.post(
        "/v1/retrieve", json={"query": "mask rate", "collection_ids": [str(collection_id)]}
    )

    assert response.status_code == 200
    assert response.json() == {"reranked": True, "results": [chunk.model_dump(mode="json")]}
    assert search.calls == [("mask rate", [collection_id], 10)]


def test_search_error_hides_details(client: TestClient, search: FakeSearch) -> None:
    search.error = SearchError("search returned 502: http://llm-gateway:8000 is down")

    response = client.post("/v1/retrieve", json={"query": "q", "collection_ids": [str(uuid4())]})

    assert response.status_code == 502
    assert response.json() == {"detail": "Search is unavailable"}


def test_empty_query_does_not_reach_search(client: TestClient, search: FakeSearch) -> None:
    response = client.post("/v1/retrieve", json={"query": "", "collection_ids": [str(uuid4())]})

    assert response.status_code == 422
    assert search.calls == []
