import json
from typing import Any

import httpx2
import openai
import pytest
from fakes import FakeProvider
from fastapi.testclient import TestClient

from llm_gateway.core.config import Settings
from llm_gateway.core.providers.errors import ProviderError
from llm_gateway.core.providers.openai_compatible import OpenAICompatibleProvider
from llm_gateway.core.providers.results import StreamEnd, StreamEvent, TextDelta

BODY = {"model": "deepseek/m", "system": "Be brief.", "prompt": "ping"}


def test_sends_deltas_then_done(client: TestClient, fake_provider: FakeProvider) -> None:
    fake_provider.stream = [TextDelta("po"), TextDelta("ng\n"), StreamEnd(3, 1)]

    response = client.post("/v1/generate/stream", json=BODY)

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.text == (
        'event: delta\ndata: {"text":"po"}\n\n'
        'event: delta\ndata: {"text":"ng\\n"}\n\n'
        'event: done\ndata: {"usage":{"input_tokens":3,"output_tokens":1}}\n\n'
    )
    assert fake_provider.calls == [("m", "Be brief.", "ping")]


def test_failure_before_first_delta_is_502(client: TestClient, fake_provider: FakeProvider) -> None:
    fake_provider.stream = [ProviderError("boom")]

    assert client.post("/v1/generate/stream", json=BODY).status_code == 502


@pytest.mark.parametrize(
    ("hangs", "detail"),
    [(False, "Provider error: boom"), (True, "Provider did not answer in time")],
)
def test_failure_in_the_middle_is_error_event(
    client: TestClient, fake_provider: FakeProvider, settings: Settings, hangs: bool, detail: str
) -> None:
    settings.stream_silence_timeout_s = 0.05
    fake_provider.stream = [TextDelta("po")] if hangs else [TextDelta("po"), ProviderError("boom")]
    fake_provider.stream_hangs = hangs

    response = client.post("/v1/generate/stream", json=BODY)

    assert response.status_code == 200
    assert response.text == (
        f'event: delta\ndata: {{"text":"po"}}\n\nevent: error\ndata: {{"detail":"{detail}"}}\n\n'
    )


def chunk(delta: dict[str, Any] | None, usage: dict[str, int] | None = None) -> str:
    choices = [] if delta is None else [{"index": 0, "delta": delta, "finish_reason": None}]
    base = {"id": "1", "object": "chat.completion.chunk", "created": 0, "model": "m"}
    return f"data: {json.dumps({**base, 'choices': choices, 'usage': usage})}\n\n"


TEXT = chunk({"reasoning_content": "hm"}) + chunk({"content": "po"}) + chunk({"content": "ng"})
USAGE = chunk(None, {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4})


async def read_stream(body: str, received: list[StreamEvent]) -> None:
    transport = httpx2.MockTransport(lambda request: httpx2.Response(200, text=body))
    provider = OpenAICompatibleProvider("test", "http://provider")
    provider._client = openai.AsyncOpenAI(
        api_key="test",
        base_url="http://provider",
        http_client=httpx2.AsyncClient(transport=transport),
    )
    async for event in provider.generate_stream("m", None, "ping"):
        received.append(event)


@pytest.mark.anyio
async def test_provider_yields_only_answer_text_and_usage() -> None:
    received: list[StreamEvent] = []

    await read_stream(TEXT + USAGE + "data: [DONE]\n\n", received)

    assert received == [TextDelta("po"), TextDelta("ng"), StreamEnd(3, 1)]


@pytest.mark.anyio
async def test_provider_reports_cut_stream() -> None:
    received: list[StreamEvent] = []

    with pytest.raises(ProviderError, match="Stream ended early"):
        await read_stream(TEXT, received)

    assert received == [TextDelta("po"), TextDelta("ng")]
