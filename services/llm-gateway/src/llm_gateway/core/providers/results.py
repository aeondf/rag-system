from dataclasses import dataclass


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
