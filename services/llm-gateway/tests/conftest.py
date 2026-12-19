import pytest
from fakes import FakeProvider
from fastapi.testclient import TestClient
from pydantic import SecretStr

from llm_gateway.core.config import Settings
from llm_gateway.core.providers.base import LLMProvider
from llm_gateway.main import create_app


@pytest.fixture
def settings() -> Settings:
    return Settings(
        deepseek_api_key=SecretStr("test"),
        openai_api_key=SecretStr("test"),
        routerai_api_key=SecretStr("test"),
    )


@pytest.fixture
def fake_provider() -> FakeProvider:
    return FakeProvider()


@pytest.fixture
def client(settings: Settings, fake_provider: FakeProvider) -> TestClient:
    app = create_app(settings)
    providers: dict[str, LLMProvider] = {"deepseek": fake_provider, "routerai": fake_provider}
    app.state.providers = providers
    return TestClient(app)
