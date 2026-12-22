from collections import Counter
from zlib import crc32

from qdrant_client import models

from search.clients.llm_gateway.errors import LLMGatewayError


class FakeLLMGateway:
    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.calls: list[tuple[str, list[str]]] = []
        self.error: LLMGatewayError | None = None
        self.vectors: dict[str, list[float]] = {}  # текст -> вектор, остальным [1, 1, ...]

    async def embed(self, model: str, texts: list[str]) -> list[list[float]]:
        self.calls.append((model, texts))
        if self.error is not None:
            raise self.error
        return [self.vectors.get(text, [1.0] * self.dim) for text in texts]


def fake_bm25(text: str, language: str) -> models.SparseVector:
    counts = Counter(crc32(word.encode()) for word in text.lower().split())
    return models.SparseVector(indices=list(counts), values=[float(n) for n in counts.values()])
