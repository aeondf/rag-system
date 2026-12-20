from search.clients.llm_gateway.errors import LLMGatewayError


class FakeLLMGateway:
    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.calls: list[tuple[str, list[str]]] = []
        self.error: LLMGatewayError | None = None

    async def embed(self, model: str, texts: list[str]) -> list[list[float]]:
        self.calls.append((model, texts))
        if self.error is not None:
            raise self.error
        return [[1.0] * self.dim for _ in texts]
