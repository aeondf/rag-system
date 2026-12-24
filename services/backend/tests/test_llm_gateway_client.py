import json

import httpx2
import pytest

from backend.clients.llm_gateway.client import LLMGatewayClient
from backend.clients.llm_gateway.errors import LLMGatewayError
from backend.clients.llm_gateway.schemas import StreamEnd, StreamEvent, TextDelta, Usage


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


DELTA = 'event: delta\ndata: {"text":"a\u2028b"}\n\n'
DONE = 'event: done\ndata: {"usage":{"input_tokens":9,"output_tokens":2}}\n\n'
ERROR = 'event: error\ndata: {"detail":"boom"}\n\n'


async def read_stream(status: int, body: str, received: list[StreamEvent]) -> None:
    headers = {"content-type": "text/event-stream"}
    client = make_client(httpx2.Response(status, headers=headers, text=body), [])
    async for event in client.generate_stream("p/m", "s", "q"):
        received.append(event)


@pytest.mark.anyio
async def test_stream_yields_deltas_and_end() -> None:
    received: list[StreamEvent] = []

    await read_stream(200, DELTA + DELTA + DONE, received)

    end = StreamEnd(usage=Usage(input_tokens=9, output_tokens=2))
    assert received == [TextDelta(text="a\u2028b"), TextDelta(text="a\u2028b"), end]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("status", "body", "message"),
    [(200, DELTA, "ended early"), (200, DELTA + ERROR, "boom"), (504, "too slow", "504: too slow")],
)
async def test_broken_stream_raises(status: int, body: str, message: str) -> None:
    with pytest.raises(LLMGatewayError, match=message):
        await read_stream(status, body, [])
