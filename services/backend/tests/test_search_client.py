import json
from collections.abc import Callable
from uuid import uuid4

import httpx2
import pytest

from backend.clients.search.client import SearchClient
from backend.clients.search.errors import SearchError

Handler = Callable[[httpx2.Request], httpx2.Response]


def make_client(handler: Handler) -> SearchClient:
    http = httpx2.AsyncClient(base_url="http://search", transport=httpx2.MockTransport(handler))
    return SearchClient(http)


@pytest.mark.anyio
async def test_posts_query_and_parses_chunks() -> None:
    requests: list[httpx2.Request] = []
    chunk = {
        "chunk_id": str(uuid4()),
        "document_id": str(uuid4()),
        "title": "BERT",
        "page": None,
        "score": 0.9,
        "text": "15%",
        "chunk_index": 7,
    }

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(200, json={"reranked": True, "results": [chunk]})

    collection_id = uuid4()
    response = await make_client(handler).search("mask rate", [collection_id], top_k=5)

    [found] = response.results
    assert (found.title, found.page, found.text) == ("BERT", None, "15%")
    assert response.reranked is True
    assert requests[0].url.path == "/v1/search"
    body = {"query": "mask rate", "collection_ids": [str(collection_id)], "top_k": 5}
    assert json.loads(requests[0].content) == body


def timeout(request: httpx2.Request) -> httpx2.Response:
    raise httpx2.ReadTimeout("slow", request=request)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("handler", "message"),
    [
        (lambda request: httpx2.Response(502, text="boom"), "502: boom"),
        (lambda request: httpx2.Response(200, json={"items": []}), "ValidationError"),
        (timeout, "ReadTimeout"),
    ],
)
async def test_failures_become_search_error(handler: Handler, message: str) -> None:
    with pytest.raises(SearchError, match=message):
        await make_client(handler).search("q", [uuid4()], top_k=5)
