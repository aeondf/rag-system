from llm_gateway.core.providers.base import GenerationResult, ProviderError


class FakeProvider:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str | None, str]] = []
        self.fail = False

    async def generate(self, model: str, system: str | None, prompt: str) -> GenerationResult:
        self.calls.append((model, system, prompt))
        if self.fail:
            raise ProviderError("boom")
        return GenerationResult(text="pong", input_tokens=3, output_tokens=1)
