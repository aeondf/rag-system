from uuid import uuid4

from fakes import FakeLLMGateway
from fastapi.testclient import TestClient

from search.clients.llm_gateway.errors import LLMGatewayError
from search.core.constants import MAX_CHUNK_CHARS, MAX_CHUNKS_PER_REQUEST


def url() -> str:
    return f"/v1/index/documents/{uuid4()}/versions/{uuid4()}"


def body(*texts: str) -> dict[str, object]:
    return {
        "collection_id": str(uuid4()),
        "title": "RAG intro",
        "language": "en",
        "is_active": True,
        "chunks": [{"text": text, "page": 1} for text in texts],
    }


def test_put_embeds_in_batches(client: TestClient, gateway: FakeLLMGateway) -> None:
    response = client.put(url(), json=body("a", "b", "c"))

    assert response.status_code == 200
    assert response.json() == {"indexed_chunks": 3}
    model = "routerai/qwen/qwen3-embedding-8b"
    assert gateway.calls == [(model, ["a", "b"]), (model, ["c"])]


def test_gateway_error_returns_502(client: TestClient, gateway: FakeLLMGateway) -> None:
    gateway.error = LLMGatewayError("llm-gateway returned 502: boom")

    response = client.put(url(), json=body("a"))

    assert response.status_code == 502
    assert response.json() == {"detail": "llm-gateway returned 502: boom"}


def test_empty_chunks_rejected(client: TestClient, gateway: FakeLLMGateway) -> None:
    response = client.put(url(), json=body())

    assert response.status_code == 422
    assert gateway.calls == []


def test_non_uuid_version_rejected(client: TestClient) -> None:
    response = client.put(f"/v1/index/documents/{uuid4()}/versions/v1", json=body("a"))

    assert response.status_code == 422


def test_delete_returns_204(client: TestClient, gateway: FakeLLMGateway) -> None:
    version_url = url()
    client.put(version_url, json=body("a"))
    gateway.calls.clear()

    response = client.delete(version_url)

    assert response.status_code == 204
    assert response.content == b""
    assert gateway.calls == []


def test_delete_missing_version_is_still_204(client: TestClient) -> None:
    response = client.delete(url())

    assert response.status_code == 204


def test_delete_non_uuid_version_rejected(client: TestClient) -> None:
    response = client.delete(f"/v1/index/documents/{uuid4()}/versions/v1")

    assert response.status_code == 422


def test_too_long_chunk_rejected(client: TestClient, gateway: FakeLLMGateway) -> None:
    response = client.put(url(), json=body("a", "x" * (MAX_CHUNK_CHARS + 1)))

    assert response.status_code == 422
    [error] = response.json()["detail"]
    assert error["loc"] == ["body", "chunks", 1, "text"]
    assert error["type"] == "string_too_long"
    assert gateway.calls == []


def test_too_many_chunks_rejected(client: TestClient, gateway: FakeLLMGateway) -> None:
    response = client.put(url(), json=body(*["a"] * (MAX_CHUNKS_PER_REQUEST + 1)))

    assert response.status_code == 422
    assert response.json()["detail"][0]["type"] == "too_long"
    assert gateway.calls == []
