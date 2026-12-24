from collections.abc import AsyncGenerator
from uuid import UUID

from backend.clients.llm_gateway.errors import LLMGatewayError
from backend.clients.llm_gateway.schemas import (
    GenerateResponse,
    StreamEnd,
    StreamEvent,
    TextDelta,
    Usage,
)
from backend.clients.search.errors import SearchError
from backend.clients.search.schemas import FoundChunk, SearchResponse


class FakeSearch:
    def __init__(self) -> None:
        self.chunks: list[FoundChunk] = []
        self.reranked = True
        self.calls: list[tuple[str, list[UUID], int]] = []
        self.error: SearchError | None = None

    async def search(self, query: str, collection_ids: list[UUID], top_k: int) -> SearchResponse:
        self.calls.append((query, collection_ids, top_k))
        if self.error is not None:
            raise self.error
        return SearchResponse(reranked=self.reranked, results=self.chunks)


class FakeLLMGateway:
    def __init__(self) -> None:
        self.text = "ok"
        self.deltas: list[str] = []
        self.calls: list[tuple[str, str, str]] = []
        self.error: LLMGatewayError | None = None

    async def generate(self, model: str, system: str, prompt: str) -> GenerateResponse:
        self.calls.append((model, system, prompt))
        if self.error is not None:
            raise self.error
        return GenerateResponse(text=self.text, usage=Usage(input_tokens=100, output_tokens=5))

    async def generate_stream(
        self, model: str, system: str, prompt: str
    ) -> AsyncGenerator[StreamEvent]:
        self.calls.append((model, system, prompt))
        for text in self.deltas:
            yield TextDelta(text=text)
        if self.error is not None:
            raise self.error
        yield StreamEnd(usage=Usage(input_tokens=100, output_tokens=5))
