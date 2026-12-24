from collections.abc import Iterator

import pytest
from fakes import FakeLLMGateway, FakeSearch
from fastapi.testclient import TestClient

from backend.api.deps import get_llm_gateway, get_search
from backend.main import create_app


@pytest.fixture
def search() -> FakeSearch:
    return FakeSearch()


@pytest.fixture
def llm_gateway() -> FakeLLMGateway:
    return FakeLLMGateway()


@pytest.fixture
def client(search: FakeSearch, llm_gateway: FakeLLMGateway) -> Iterator[TestClient]:
    app = create_app()
    app.dependency_overrides[get_search] = lambda: search
    app.dependency_overrides[get_llm_gateway] = lambda: llm_gateway
    with TestClient(app) as client:
        yield client
