from collections.abc import Iterator

import pytest
from fakes import FakeLLMGateway
from fastapi import FastAPI
from fastapi.testclient import TestClient

from search.api.deps import get_llm_gateway
from search.core.config import Settings
from search.main import create_app

DIM = 4


@pytest.fixture
def gateway() -> FakeLLMGateway:
    return FakeLLMGateway(dim=DIM)


@pytest.fixture
def app(gateway: FakeLLMGateway) -> FastAPI:
    settings = Settings(qdrant_url=":memory:", embedding_dim=DIM, embedding_batch_size=2)
    app = create_app(settings)
    app.dependency_overrides[get_llm_gateway] = lambda: gateway
    return app


@pytest.fixture
def client(app: FastAPI) -> Iterator[TestClient]:
    with TestClient(app) as client:
        yield client
