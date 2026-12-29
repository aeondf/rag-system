from uuid import uuid4

from fastapi.testclient import TestClient

from knowledge.core.constants import MAX_NAME_CHARS


def test_created_collections_are_listed(client: TestClient) -> None:
    first = client.post("/v1/collections", json={"name": "  ML articles "})
    second = client.post("/v1/collections", json={"name": "Blockchain"})

    assert first.status_code == 201
    assert first.json()["name"] == "ML articles"
    assert client.get("/v1/collections").json() == [first.json(), second.json()]


def test_duplicate_name_returns_409(client: TestClient) -> None:
    client.post("/v1/collections", json={"name": "ML articles"})

    response = client.post("/v1/collections", json={"name": "ML articles"})

    assert response.status_code == 409
    assert response.json() == {"detail": "Collection with this name already exists"}


def test_blank_or_too_long_name_rejected(client: TestClient) -> None:
    for name in ["   ", "x" * (MAX_NAME_CHARS + 1)]:
        assert client.post("/v1/collections", json={"name": name}).status_code == 422


def test_delete_empty_collection(client: TestClient) -> None:
    collection = client.post("/v1/collections", json={"name": "ML articles"}).json()

    response = client.delete(f"/v1/collections/{collection['id']}")

    assert response.status_code == 204
    assert client.get("/v1/collections").json() == []


def test_delete_missing_collection_is_still_204(client: TestClient) -> None:
    assert client.delete(f"/v1/collections/{uuid4()}").status_code == 204


def test_delete_collection_with_documents_returns_409(client: TestClient) -> None:
    collection = client.post("/v1/collections", json={"name": "ML articles"}).json()
    client.post(f"/v1/collections/{collection['id']}/documents", json={"title": "HyDE"})

    response = client.delete(f"/v1/collections/{collection['id']}")

    assert response.status_code == 409
    assert client.get("/v1/collections").json() == [collection]
