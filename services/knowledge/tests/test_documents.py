from uuid import uuid4

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def documents_url(client: TestClient) -> str:
    collection = client.post("/v1/collections", json={"name": "ML articles"}).json()
    return f"/v1/collections/{collection['id']}/documents"


def test_created_document_is_listed_and_readable(client: TestClient, documents_url: str) -> None:
    body = {"title": "HyDE", "source_uri": "https://arxiv.org/abs/2212.10496"}

    response = client.post(documents_url, json=body)

    assert response.status_code == 201
    document = response.json()
    assert document["title"] == "HyDE"
    assert document["active_version_id"] is None
    assert client.get(documents_url).json() == [document]
    assert client.get(f"/v1/documents/{document['id']}").json() == document


def test_missing_collection_returns_404(client: TestClient) -> None:
    url = f"/v1/collections/{uuid4()}/documents"

    for response in [client.post(url, json={"title": "HyDE"}), client.get(url)]:
        assert response.status_code == 404
        assert response.json() == {"detail": "Collection not found"}


def test_empty_collection_returns_empty_list(client: TestClient, documents_url: str) -> None:
    response = client.get(documents_url)

    assert response.status_code == 200
    assert response.json() == []


def test_deleted_document_is_hidden(client: TestClient, documents_url: str) -> None:
    kept = client.post(documents_url, json={"title": "RAG"}).json()
    deleted = client.post(documents_url, json={"title": "HyDE"}).json()

    response = client.delete(f"/v1/documents/{deleted['id']}")

    assert response.status_code == 204
    assert client.get(documents_url).json() == [kept]
    assert client.get(f"/v1/documents/{deleted['id']}").status_code == 404


def test_delete_missing_document_is_still_204(client: TestClient) -> None:
    assert client.delete(f"/v1/documents/{uuid4()}").status_code == 204
