from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class GenerationResult:
    text: str
    input_tokens: int
    output_tokens: int


class ProviderError(Exception):
    pass


class LLMProvider(Protocol):
    async def generate(self, model: str, system: str | None, prompt: str) -> GenerationResult: ...
