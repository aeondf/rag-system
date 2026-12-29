from collections.abc import Iterator

import httpx2
import pytest
from fakes import FakeKnowledgeServer, FakeLLMGateway, FakeSearch
from fastapi.testclient import TestClient

from backend.api.deps import get_knowledge, get_llm_gateway, get_search
from backend.clients.knowledge.client import KnowledgeClient
from backend.main import create_app


@pytest.fixture
def search() -> FakeSearch:
    return FakeSearch()


@pytest.fixture
def llm_gateway() -> FakeLLMGateway:
    return FakeLLMGateway()


@pytest.fixture
def knowledge() -> FakeKnowledgeServer:
    return FakeKnowledgeServer()


@pytest.fixture
def client(
    search: FakeSearch, llm_gateway: FakeLLMGateway, knowledge: FakeKnowledgeServer
) -> Iterator[TestClient]:
    knowledge_http = httpx2.AsyncClient(
        base_url="http://knowledge", transport=httpx2.MockTransport(knowledge)
    )
    app = create_app()
    app.dependency_overrides[get_search] = lambda: search
    app.dependency_overrides[get_llm_gateway] = lambda: llm_gateway
    app.dependency_overrides[get_knowledge] = lambda: KnowledgeClient(knowledge_http)
    with TestClient(app) as client:
        yield client
