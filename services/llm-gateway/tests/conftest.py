import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from llm_gateway.core.config import Settings
from llm_gateway.main import create_app


@pytest.fixture
def settings() -> Settings:
    return Settings(
        deepseek_api_key=SecretStr("test"),
        openai_api_key=SecretStr("test"),
        routerai_api_key=SecretStr("test"),
    )


@pytest.fixture
def client(settings: Settings) -> TestClient:
    return TestClient(create_app(settings))
