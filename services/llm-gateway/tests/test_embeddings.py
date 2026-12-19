from fakes import FakeProvider
from fastapi.testclient import TestClient

MODEL = "routerai/qwen/qwen3-embedding-8b"


def test_returns_one_vector_per_text(client: TestClient, fake_provider: FakeProvider) -> None:
    response = client.post("/v1/embeddings", json={"model": MODEL, "texts": ["a", "b"]})

    assert response.status_code == 200
    assert response.json() == {
        "model": MODEL,
        "embeddings": [[0.0, 0.5], [1.0, 0.5]],
        "usage": {"input_tokens": 2},
    }
    assert fake_provider.embed_calls == [("qwen/qwen3-embedding-8b", ["a", "b"])]


def test_empty_list_returns_422(client: TestClient) -> None:
    response = client.post("/v1/embeddings", json={"model": MODEL, "texts": []})

    assert response.status_code == 422


def test_empty_text_returns_422(client: TestClient) -> None:
    response = client.post("/v1/embeddings", json={"model": MODEL, "texts": ["a", ""]})

    assert response.status_code == 422


def test_unknown_provider_returns_400(client: TestClient) -> None:
    response = client.post("/v1/embeddings", json={"model": "nope/model", "texts": ["a"]})

    assert response.status_code == 400


def test_provider_error_returns_502(client: TestClient, fake_provider: FakeProvider) -> None:
    fake_provider.fail = True

    response = client.post("/v1/embeddings", json={"model": MODEL, "texts": ["a"]})

    assert response.status_code == 502
    assert response.json() == {"detail": "Provider error: boom"}
