from typing import Any
from uuid import UUID, uuid4

import pytest
from fakes import FakeLLMGateway
from fastapi.testclient import TestClient

from search.clients.llm_gateway.errors import LLMGatewayError
from search.core.constants import MAX_QUERY_CHARS

# Косинусная близость к запросу "pets": cats ~0.99, dogs ~0.71, cars 0.
VECTORS = {
    "pets": [1.0, 0.0, 0.0, 0.0],
    "cats": [1.0, 0.1, 0.0, 0.0],
    "dogs": [1.0, 1.0, 0.0, 0.0],
    "cars": [0.0, 0.0, 1.0, 0.0],
}


@pytest.fixture(autouse=True)
def vectors(gateway: FakeLLMGateway) -> None:
    gateway.vectors.update(VECTORS)


def put_version(
    client: TestClient, collection_id: UUID, *texts: str, is_active: bool = True
) -> None:
    body = {
        "collection_id": str(collection_id),
        "title": "Pets",
        "language": "en",
        "is_active": is_active,
        "chunks": [{"text": text, "page": 1} for text in texts],
    }
    response = client.put(f"/v1/index/documents/{uuid4()}/versions/{uuid4()}", json=body)
    assert response.status_code == 200


def search(
    client: TestClient, *collection_ids: UUID, top_k: int = 10, mode: str = "dense"
) -> list[dict[str, Any]]:
    response = client.post(
        "/v1/search",
        json={
            "query": "pets",
            "collection_ids": [str(c) for c in collection_ids],
            "top_k": top_k,
            "mode": mode,
            "rerank": False,
        },
    )
    assert response.status_code == 200
    results: list[dict[str, Any]] = response.json()["results"]
    return results


def test_results_ranked_by_similarity(client: TestClient, gateway: FakeLLMGateway) -> None:
    collection_id = uuid4()
    put_version(client, collection_id, "cars", "dogs", "cats")

    results = search(client, collection_id)

    assert [hit["text"] for hit in results] == ["cats", "dogs", "cars"]
    assert results[0]["score"] > results[1]["score"] > results[2]["score"]
    assert results[0]["collection_id"] == str(collection_id)
    assert results[0]["chunk_index"] == 2
    assert results[0]["title"] == "Pets"
    assert gateway.calls[-1] == ("routerai/qwen/qwen3-embedding-8b", ["pets"])


def test_filters_by_collections(client: TestClient) -> None:
    first, second = uuid4(), uuid4()
    put_version(client, first, "cats")
    put_version(client, second, "dogs")

    assert [hit["text"] for hit in search(client, first)] == ["cats"]
    assert [hit["text"] for hit in search(client, first, second)] == ["cats", "dogs"]


def test_inactive_versions_are_hidden(client: TestClient) -> None:
    collection_id = uuid4()
    put_version(client, collection_id, "cats")
    put_version(client, collection_id, "dogs", is_active=False)

    assert [hit["text"] for hit in search(client, collection_id)] == ["cats"]


def test_bm25_finds_chunks_by_words(client: TestClient, gateway: FakeLLMGateway) -> None:
    collection_id = uuid4()
    put_version(client, collection_id, "wild pets", "cats")
    put_version(client, uuid4(), "pets of another collection")
    gateway.calls.clear()

    results = search(client, collection_id, mode="bm25")

    assert [hit["text"] for hit in results] == ["wild pets"]
    assert gateway.calls == []


def test_hybrid_lifts_chunk_found_by_both(client: TestClient) -> None:
    collection_id = uuid4()
    put_version(client, collection_id, "cats", "dogs", "wild pets")
    put_version(client, uuid4(), "pets of another collection")

    results = search(client, collection_id, mode="hybrid")

    # По смыслу "wild pets" третий, но только в нём есть слово из вопроса.
    assert [hit["text"] for hit in results] == ["wild pets", "cats", "dogs"]


def test_default_is_hybrid_with_rerank(client: TestClient, gateway: FakeLLMGateway) -> None:
    collection_id = uuid4()
    put_version(client, collection_id, "cats", "dogs", "wild pets")
    gateway.relevance = {"dogs": 0.9, "cats": 0.4}

    response = client.post(
        "/v1/search", json={"query": "pets", "collection_ids": [str(collection_id)], "top_k": 2}
    )

    assert response.json()["reranked"] is True
    hits = [(hit["text"], hit["score"]) for hit in response.json()["results"]]
    assert hits == [("dogs", 0.9), ("cats", 0.4)]
    # Реранкер получил порядок гибрида и больше чанков, чем просили.
    assert gateway.calls[-1] == ("routerai/voyageai/rerank-3", ["wild pets", "cats", "dogs"])


def test_rerank_failure_keeps_search_order(client: TestClient, gateway: FakeLLMGateway) -> None:
    collection_id = uuid4()
    put_version(client, collection_id, "cats", "dogs", "wild pets")
    gateway.rerank_error = LLMGatewayError("llm-gateway returned 504: too slow")

    response = client.post(
        "/v1/search", json={"query": "pets", "collection_ids": [str(collection_id)], "top_k": 2}
    )

    assert response.status_code == 200
    assert response.json()["reranked"] is False
    assert [hit["text"] for hit in response.json()["results"]] == ["wild pets", "cats"]


def test_rerank_skipped_when_nothing_found(client: TestClient, gateway: FakeLLMGateway) -> None:
    response = client.post("/v1/search", json={"query": "pets", "collection_ids": [str(uuid4())]})

    assert response.json() == {"reranked": False, "results": []}
    assert len(gateway.calls) == 1


def test_top_k_limits_results(client: TestClient) -> None:
    collection_id = uuid4()
    put_version(client, collection_id, "cats", "dogs", "cars")

    assert [hit["text"] for hit in search(client, collection_id, top_k=2)] == ["cats", "dogs"]


def test_empty_collection_ids_rejected(client: TestClient) -> None:
    response = client.post("/v1/search", json={"query": "pets", "collection_ids": []})

    assert response.status_code == 422


def test_gateway_error_returns_502(client: TestClient, gateway: FakeLLMGateway) -> None:
    gateway.error = LLMGatewayError("llm-gateway returned 502: boom")

    response = client.post("/v1/search", json={"query": "pets", "collection_ids": [str(uuid4())]})

    assert response.status_code == 502


def test_too_long_query_rejected(client: TestClient, gateway: FakeLLMGateway) -> None:
    query = "x" * (MAX_QUERY_CHARS + 1)

    response = client.post("/v1/search", json={"query": query, "collection_ids": [str(uuid4())]})

    assert response.status_code == 422
    assert gateway.calls == []
