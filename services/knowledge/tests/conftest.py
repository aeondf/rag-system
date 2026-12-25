import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from knowledge.core.config import Settings
from knowledge.main import create_app


@pytest.fixture
def client() -> TestClient:
    # Без `with` lifespan не запускается, поэтому база для этих тестов не нужна.
    return TestClient(create_app(Settings(database_url=SecretStr("postgresql://unused"))))
