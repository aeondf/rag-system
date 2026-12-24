from fakes import FakeProvider
from fastapi.testclient import TestClient

from llm_gateway.core.config import Settings

MODEL = "deepseek/deepseek-chat"


def test_returns_provider_answer(client: TestClient, fake_provider: FakeProvider) -> None:
    response = client.post(
        "/v1/generate", json={"model": MODEL, "system": "Be brief.", "prompt": "ping"}
    )

    assert response.status_code == 200
    assert response.json() == {
        "model": MODEL,
        "text": "pong",
        "usage": {"input_tokens": 3, "output_tokens": 1},
    }
    assert fake_provider.calls == [("deepseek-chat", "Be brief.", "ping")]


def test_default_system_prompt_when_system_omitted(
    client: TestClient, fake_provider: FakeProvider, settings: Settings
) -> None:
    response = client.post("/v1/generate", json={"model": MODEL, "prompt": "ping"})

    assert response.status_code == 200
    assert fake_provider.calls == [("deepseek-chat", settings.default_system_prompt, "ping")]


def test_empty_system_disables_default(client: TestClient, fake_provider: FakeProvider) -> None:
    response = client.post("/v1/generate", json={"model": MODEL, "system": "", "prompt": "ping"})

    assert response.status_code == 200
    assert fake_provider.calls == [("deepseek-chat", "", "ping")]


def test_model_name_may_contain_slashes(client: TestClient, fake_provider: FakeProvider) -> None:
    response = client.post(
        "/v1/generate",
        json={"model": "routerai/deepseek/deepseek-chat", "system": "x", "prompt": "ping"},
    )

    assert response.status_code == 200
    assert fake_provider.calls == [("deepseek/deepseek-chat", "x", "ping")]


def test_json_schema_reaches_the_provider(client: TestClient, fake_provider: FakeProvider) -> None:
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}}

    client.post("/v1/generate", json={"model": MODEL, "prompt": "ping", "json_schema": schema})

    assert fake_provider.json_schemas == [schema]


def test_unknown_provider_returns_400(client: TestClient) -> None:
    response = client.post("/v1/generate", json={"model": "nope/some-model", "prompt": "ping"})

    assert response.status_code == 400


def test_model_without_provider_returns_422(client: TestClient) -> None:
    response = client.post("/v1/generate", json={"model": "deepseek-chat", "prompt": "ping"})

    assert response.status_code == 422


def test_empty_prompt_returns_422(client: TestClient) -> None:
    response = client.post("/v1/generate", json={"model": MODEL, "prompt": ""})

    assert response.status_code == 422


def test_provider_error_returns_502(client: TestClient, fake_provider: FakeProvider) -> None:
    fake_provider.fail = True

    response = client.post("/v1/generate", json={"model": MODEL, "prompt": "ping"})

    assert response.status_code == 502
