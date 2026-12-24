import json

import httpx2
import pytest

from backend.clients.llm_gateway.client import LLMGatewayClient
from backend.clients.llm_gateway.errors import LLMGatewayError


def make_client(response: httpx2.Response, requests: list[httpx2.Request]) -> LLMGatewayClient:
    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return response

    transport = httpx2.MockTransport(handler)
    return LLMGatewayClient(httpx2.AsyncClient(base_url="http://gateway", transport=transport))


@pytest.mark.anyio
async def test_posts_prompt_and_parses_answer() -> None:
    requests: list[httpx2.Request] = []
    body = {"model": "p/m", "text": "15% [1]", "usage": {"input_tokens": 9, "output_tokens": 2}}

    result = await make_client(httpx2.Response(200, json=body), requests).generate("p/m", "s", "q")

    assert (result.text, result.usage.output_tokens) == ("15% [1]", 2)
    assert requests[0].url.path == "/v1/generate"
    assert json.loads(requests[0].content) == {"model": "p/m", "system": "s", "prompt": "q"}


@pytest.mark.anyio
async def test_error_status_raises() -> None:
    with pytest.raises(LLMGatewayError, match="502: boom"):
        await make_client(httpx2.Response(502, text="boom"), []).generate("p/m", "s", "q")
