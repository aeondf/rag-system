import logging
from collections.abc import AsyncGenerator
from contextlib import aclosing

from pydantic import BaseModel

from backend.clients.llm_gateway.errors import LLMGatewayError
from backend.clients.llm_gateway.schemas import StreamEvent, TextDelta
from backend.clients.search.schemas import SearchResponse
from backend.rag.citations import build_citations
from backend.schemas.v1.rag import DeltaEvent, DoneEvent, ErrorEvent, Usage

logger = logging.getLogger(__name__)


async def answer_to_sse(
    first: StreamEvent, events: AsyncGenerator[StreamEvent], found: SearchResponse
) -> AsyncGenerator[str]:
    answer = ""
    event = first
    async with aclosing(events):
        try:
            while isinstance(event, TextDelta):
                answer += event.text
                yield _sse("delta", DeltaEvent(text=event.text))
                event = await anext(events)

            done = DoneEvent(
                citations=build_citations(answer, found.results),
                reranked=found.reranked,
                usage=Usage(
                    input_tokens=event.usage.input_tokens, output_tokens=event.usage.output_tokens
                ),
            )
            yield _sse("done", done)
        except LLMGatewayError as exc:
            logger.error("%s", exc)
            yield _sse("error", ErrorEvent(detail="Answer generation is unavailable"))


def _sse(event: str, data: BaseModel) -> str:
    return f"event: {event}\ndata: {data.model_dump_json()}\n\n"
