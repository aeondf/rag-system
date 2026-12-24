from collections.abc import AsyncGenerator
from typing import Any, Protocol

from llm_gateway.core.providers.results import (
    EmbeddingResult,
    GenerationResult,
    RerankHit,
    StreamEvent,
)


class LLMProvider(Protocol):
    async def generate(
        self, model: str, system: str | None, prompt: str, json_schema: dict[str, Any] | None
    ) -> GenerationResult: ...

    def generate_stream(
        self, model: str, system: str | None, prompt: str
    ) -> AsyncGenerator[StreamEvent]: ...

    async def embed(self, model: str, texts: list[str]) -> EmbeddingResult: ...

    async def rerank(
        self, model: str, query: str, documents: list[str], top_n: int | None
    ) -> list[RerankHit]: ...
