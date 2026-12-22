import json
from collections.abc import Callable

import httpx2
import pytest

from search.clients.llm_gateway.client import LLMGatewayClient
from search.clients.llm_gateway.errors import LLMGatewayError

Handler = Callable[[httpx2.Request], httpx2.Response]


def make_client(handler: Handler) -> LLMGatewayClient:
    http = httpx2.AsyncClient(base_url="http://gateway", transport=httpx2.MockTransport(handler))
    return LLMGatewayClient(http)


@pytest.mark.anyio
async def test_embed_posts_texts_and_returns_vectors() -> None:
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        body = {"model": "p/m", "embeddings": [[0.1, 0.2]], "usage": {"input_tokens": 1}}
        return httpx2.Response(200, json=body)

    vectors = await make_client(handler).embed("p/m", ["a"])

    assert vectors == [[0.1, 0.2]]
    assert requests[0].method == "POST"
    assert requests[0].url.path == "/v1/embeddings"
    assert json.loads(requests[0].content) == {"model": "p/m", "texts": ["a"]}


@pytest.mark.anyio
async def test_rerank_posts_documents_and_returns_scores() -> None:
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        results = [{"index": 1, "relevance_score": 0.9}]
        return httpx2.Response(200, json={"model": "p/m", "results": results})

    [item] = await make_client(handler).rerank("p/m", "q", ["a", "b"], top_n=1)

    assert (item.index, item.relevance_score) == (1, 0.9)
    assert requests[0].url.path == "/v1/rerank"
    body = {"model": "p/m", "query": "q", "documents": ["a", "b"], "top_n": 1}
    assert json.loads(requests[0].content) == body


@pytest.mark.anyio
async def test_error_status_raises_with_code() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(502, json={"detail": "Provider error: boom"})

    with pytest.raises(LLMGatewayError, match="502"):
        await make_client(handler).embed("p/m", ["a"])


@pytest.mark.anyio
async def test_unexpected_body_raises() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json={"vectors": []})

    with pytest.raises(LLMGatewayError, match="ValidationError"):
        await make_client(handler).embed("p/m", ["a"])


@pytest.mark.anyio
async def test_connection_error_raises() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("refused", request=request)

    with pytest.raises(LLMGatewayError, match="ConnectError"):
        await make_client(handler).embed("p/m", ["a"])
