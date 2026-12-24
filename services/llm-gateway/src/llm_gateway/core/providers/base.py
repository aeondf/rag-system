from collections.abc import AsyncGenerator
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class GenerationResult:
    text: str
    input_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class TextDelta:
    text: str


@dataclass(frozen=True)
class StreamEnd:
    input_tokens: int
    output_tokens: int


type StreamEvent = TextDelta | StreamEnd


@dataclass(frozen=True)
class EmbeddingResult:
    vectors: list[list[float]]
    input_tokens: int


@dataclass(frozen=True)
class RerankHit:
    index: int
    relevance_score: float


class ProviderError(Exception):
    pass


class LLMProvider(Protocol):
    async def generate(self, model: str, system: str | None, prompt: str) -> GenerationResult: ...

    def generate_stream(
        self, model: str, system: str | None, prompt: str
    ) -> AsyncGenerator[StreamEvent]: ...

    async def embed(self, model: str, texts: list[str]) -> EmbeddingResult: ...

    async def rerank(
        self, model: str, query: str, documents: list[str], top_n: int | None
    ) -> list[RerankHit]: ...
