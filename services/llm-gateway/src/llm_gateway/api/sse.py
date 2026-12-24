import asyncio
import logging
from collections.abc import AsyncGenerator
from contextlib import aclosing

from pydantic import BaseModel

from llm_gateway.core.providers.errors import ProviderError
from llm_gateway.core.providers.results import StreamEvent, TextDelta
from llm_gateway.schemas.v1.generate import Usage
from llm_gateway.schemas.v1.generate_stream import DeltaEvent, DoneEvent, ErrorEvent

logger = logging.getLogger(__name__)


async def events_to_sse(
    first: StreamEvent, events: AsyncGenerator[StreamEvent], timeout_s: float
) -> AsyncGenerator[str]:
    event = first
    async with aclosing(events):
        try:
            while isinstance(event, TextDelta):
                yield _sse("delta", DeltaEvent(text=event.text))
                event = await next_event(events, timeout_s)
            usage = Usage(input_tokens=event.input_tokens, output_tokens=event.output_tokens)
            yield _sse("done", DoneEvent(usage=usage))
        except (ProviderError, TimeoutError) as exc:
            timed_out = isinstance(exc, TimeoutError)
            detail = "Provider did not answer in time" if timed_out else f"Provider error: {exc}"
            logger.warning("Stream broke in the middle: %s", detail)
            yield _sse("error", ErrorEvent(detail=detail))


async def next_event(events: AsyncGenerator[StreamEvent], timeout_s: float) -> StreamEvent:
    async with asyncio.timeout(timeout_s):
        return await anext(events)


def _sse(event: str, data: BaseModel) -> str:
    return f"event: {event}\ndata: {data.model_dump_json()}\n\n"
