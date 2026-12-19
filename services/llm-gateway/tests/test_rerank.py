from fakes import FakeProvider
from fastapi.testclient import TestClient

MODEL = "routerai/cohere/rerank-v3.5"


def test_returns_scored_indexes(client: TestClient, fake_provider: FakeProvider) -> None:
    response = client.post(
        "/v1/rerank", json={"model": MODEL, "query": "q", "documents": ["a", "b", "c"]}
    )

    assert response.status_code == 200
    assert response.json() == {
        "model": MODEL,
        "results": [
            {"index": 2, "relevance_score": 0.2},
            {"index": 1, "relevance_score": 0.1},
            {"index": 0, "relevance_score": 0.0},
        ],
    }
    assert fake_provider.rerank_calls == [("cohere/rerank-v3.5", "q", ["a", "b", "c"], None)]


def test_top_n_is_passed_to_provider(client: TestClient, fake_provider: FakeProvider) -> None:
    response = client.post(
        "/v1/rerank", json={"model": MODEL, "query": "q", "documents": ["a", "b"], "top_n": 1}
    )

    assert response.status_code == 200
    assert response.json()["results"] == [{"index": 1, "relevance_score": 0.1}]
    assert fake_provider.rerank_calls[0][3] == 1


def test_empty_documents_return_422(client: TestClient) -> None:
    response = client.post("/v1/rerank", json={"model": MODEL, "query": "q", "documents": []})

    assert response.status_code == 422


def test_zero_top_n_returns_422(client: TestClient) -> None:
    response = client.post(
        "/v1/rerank", json={"model": MODEL, "query": "q", "documents": ["a"], "top_n": 0}
    )

    assert response.status_code == 422


def test_provider_error_returns_502(client: TestClient, fake_provider: FakeProvider) -> None:
    fake_provider.fail = True

    response = client.post("/v1/rerank", json={"model": MODEL, "query": "q", "documents": ["a"]})

    assert response.status_code == 502
