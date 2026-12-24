from collections import Counter
from zlib import crc32

from qdrant_client import models

from search.clients.llm_gateway.errors import LLMGatewayError
from search.clients.llm_gateway.schemas import RerankItem


class FakeLLMGateway:
    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.calls: list[tuple[str, list[str]]] = []
        self.error: LLMGatewayError | None = None
        self.rerank_error: LLMGatewayError | None = None
        self.vectors: dict[str, list[float]] = {}  # текст -> вектор, остальным [1, 1, ...]
        self.relevance: dict[str, float] = {}  # текст -> скор реранкера, остальным 0

    async def embed(self, model: str, texts: list[str]) -> list[list[float]]:
        self.calls.append((model, texts))
        if self.error is not None:
            raise self.error
        return [self.vectors.get(text, [1.0] * self.dim) for text in texts]

    async def rerank(
        self, model: str, query: str, documents: list[str], top_n: int
    ) -> list[RerankItem]:
        self.calls.append((model, documents))
        if self.rerank_error is not None:
            raise self.rerank_error
        scores = [self.relevance.get(text, 0.0) for text in documents]
        items = [RerankItem(index=i, relevance_score=score) for i, score in enumerate(scores)]
        return sorted(items, key=lambda item: item.relevance_score, reverse=True)[:top_n]


def fake_bm25(text: str, language: str) -> models.SparseVector:
    counts = Counter(crc32(word.encode()) for word in text.lower().split())
    return models.SparseVector(indices=list(counts), values=[float(n) for n in counts.values()])
