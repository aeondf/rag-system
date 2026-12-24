from collections.abc import AsyncGenerator

import httpx2

from backend.clients.llm_gateway.errors import LLMGatewayError, gateway_errors
from backend.clients.llm_gateway.schemas import (
    GenerateResponse,
    StreamEnd,
    StreamEvent,
    TextDelta,
)


class LLMGatewayClient:
    def __init__(self, http: httpx2.AsyncClient) -> None:
        self._http = http

    async def generate(self, model: str, system: str, prompt: str) -> GenerateResponse:
        body = {"model": model, "system": system, "prompt": prompt}
        with gateway_errors():
            response = await self._http.post("/v1/generate", json=body)
            response.raise_for_status()
            return GenerateResponse.model_validate_json(response.content)

    async def generate_stream(
        self, model: str, system: str, prompt: str
    ) -> AsyncGenerator[StreamEvent]:
        body = {"model": model, "system": system, "prompt": prompt}
        end = None
        with gateway_errors():
            async with self._http.stream("POST", "/v1/generate/stream", json=body) as response:
                if response.is_error:
                    await response.aread()  # без этого текст ошибки не прочитать
                response.raise_for_status()

                async for sse in httpx2.EventSource(response):
                    if sse.event == "delta":
                        yield TextDelta.model_validate_json(sse.data)
                    elif sse.event == "done":
                        end = StreamEnd.model_validate_json(sse.data)
                    elif sse.event == "error":
                        raise LLMGatewayError(f"llm-gateway stream failed: {sse.data}")

        if end is None:
            raise LLMGatewayError("llm-gateway stream ended early")
        yield end
