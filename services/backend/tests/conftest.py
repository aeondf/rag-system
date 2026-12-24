from collections.abc import Iterator

import pytest
from fakes import FakeSearch
from fastapi.testclient import TestClient

from backend.api.deps import get_search
from backend.main import create_app


@pytest.fixture
def search() -> FakeSearch:
    return FakeSearch()


@pytest.fixture
def client(search: FakeSearch) -> Iterator[TestClient]:
    app = create_app()
    app.dependency_overrides[get_search] = lambda: search
    with TestClient(app) as client:
        yield client
