from llm_gateway.core.providers.base import (
    EmbeddingResult,
    GenerationResult,
    ProviderError,
    RerankHit,
)


class FakeProvider:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str | None, str]] = []
        self.embed_calls: list[tuple[str, list[str]]] = []
        self.rerank_calls: list[tuple[str, str, list[str], int | None]] = []
        self.fail = False

    async def generate(self, model: str, system: str | None, prompt: str) -> GenerationResult:
        self.calls.append((model, system, prompt))
        if self.fail:
            raise ProviderError("boom")
        return GenerationResult(text="pong", input_tokens=3, output_tokens=1)

    async def embed(self, model: str, texts: list[str]) -> EmbeddingResult:
        self.embed_calls.append((model, texts))
        if self.fail:
            raise ProviderError("boom")
        return EmbeddingResult(
            vectors=[[float(i), 0.5] for i in range(len(texts))], input_tokens=len(texts)
        )

    async def rerank(
        self, model: str, query: str, documents: list[str], top_n: int | None
    ) -> list[RerankHit]:
        self.rerank_calls.append((model, query, documents, top_n))
        if self.fail:
            raise ProviderError("boom")
        # Чем дальше документ в списке, тем он «релевантнее».
        hits = [RerankHit(index=i, relevance_score=i / 10) for i in reversed(range(len(documents)))]
        return hits[:top_n]
