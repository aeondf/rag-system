import asyncio
import logging
from collections.abc import AsyncGenerator
from contextlib import aclosing

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from llm_gateway.api.deps import resolve_provider
from llm_gateway.core.config import Settings
from llm_gateway.core.providers.base import ProviderError, StreamEvent, TextDelta
from llm_gateway.schemas.v1.generate import GenerateRequest, Usage
from llm_gateway.schemas.v1.generate_stream import DeltaEvent, DoneEvent, ErrorEvent

logger = logging.getLogger(__name__)

router = APIRouter(tags=["generate"])


@router.post(
    "/generate/stream",
    response_class=StreamingResponse,
    description="Server-Sent Events: many `delta`, then one `done` or `error`.",
)
async def generate_stream(body: GenerateRequest, request: Request) -> StreamingResponse:
    provider, model = resolve_provider(request, body.model)
    settings: Settings = request.app.state.settings
    system = settings.default_system_prompt if body.system is None else body.system
    timeout_s = settings.stream_silence_timeout_s

    events = provider.generate_stream(model, system, body.prompt)
    # Первое событие ждём до отправки кода 200: сбой здесь ещё станет обычным 502 или 504.
    first = await _next_event(events, timeout_s)

    return StreamingResponse(_to_sse(first, events, timeout_s), media_type="text/event-stream")


async def _to_sse(
    first: StreamEvent, events: AsyncGenerator[StreamEvent], timeout_s: float
) -> AsyncGenerator[str]:
    event = first
    async with aclosing(events):
        try:
            while isinstance(event, TextDelta):
                yield _sse("delta", DeltaEvent(text=event.text))
                event = await _next_event(events, timeout_s)
            usage = Usage(input_tokens=event.input_tokens, output_tokens=event.output_tokens)
            yield _sse("done", DoneEvent(usage=usage))
        except (ProviderError, TimeoutError) as exc:
            timed_out = isinstance(exc, TimeoutError)
            detail = "Provider did not answer in time" if timed_out else f"Provider error: {exc}"
            logger.warning("Stream broke in the middle: %s", detail)
            yield _sse("error", ErrorEvent(detail=detail))


async def _next_event(events: AsyncGenerator[StreamEvent], timeout_s: float) -> StreamEvent:
    async with asyncio.timeout(timeout_s):
        return await anext(events)


def _sse(event: str, data: BaseModel) -> str:
    return f"event: {event}\ndata: {data.model_dump_json()}\n\n"
