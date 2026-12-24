import asyncio
from typing import Any

import httpx2
import openai
import pytest
from fastapi.testclient import TestClient

from llm_gateway.core.config import Settings
from llm_gateway.core.providers.openai_compatible import OpenAICompatibleProvider
from llm_gateway.main import create_app


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/v1/generate", {"prompt": "q"}),
        ("/v1/embeddings", {"texts": ["a"]}),
        ("/v1/rerank", {"query": "q", "documents": ["a"]}),
    ],
)
def test_deadline_covers_retries(settings: Settings, path: str, body: dict[str, Any]) -> None:
    attempts = 0

    async def always_busy(request: httpx2.Request) -> httpx2.Response:
        nonlocal attempts
        attempts += 1
        await asyncio.sleep(0.04)
        return httpx2.Response(503, headers={"retry-after-ms": "1"})

    provider = OpenAICompatibleProvider("test", "http://provider")
    provider._client = openai.AsyncOpenAI(
        api_key="test",
        base_url="http://provider",
        max_retries=100,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(always_busy)),
    )
    limits = {"generate_timeout_s": 0.2, "embeddings_timeout_s": 0.2, "rerank_timeout_s": 0.2}
    app = create_app(settings.model_copy(update=limits))
    app.state.providers = {"routerai": provider}

    response = TestClient(app).post(path, json={"model": "routerai/m", **body})

    assert response.status_code == 504
    assert response.json() == {"detail": "Provider did not answer in time"}
    assert attempts > 1
