from collections.abc import Iterator
from contextlib import contextmanager

import openai
from openai.types.chat import ChatCompletionMessageParam

from llm_gateway.core.providers.base import EmbeddingResult, GenerationResult, ProviderError


class OpenAICompatibleProvider:
    def __init__(self, api_key: str, base_url: str, timeout_s: float) -> None:
        self._client = openai.AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=timeout_s)

    async def generate(self, model: str, system: str | None, prompt: str) -> GenerationResult:
        messages: list[ChatCompletionMessageParam] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        with _provider_errors():
            response = await self._client.chat.completions.create(model=model, messages=messages)

        usage = response.usage
        return GenerationResult(
            text=response.choices[0].message.content or "",
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
        )

    async def embed(self, model: str, texts: list[str]) -> EmbeddingResult:
        with _provider_errors():
            response = await self._client.embeddings.create(model=model, input=texts)

        items = sorted(response.data, key=lambda item: item.index)
        return EmbeddingResult(
            vectors=[item.embedding for item in items],
            input_tokens=response.usage.prompt_tokens,
        )


@contextmanager
def _provider_errors() -> Iterator[None]:
    # Текст ошибки провайдера наружу не отдаём: OpenAI, например, повторяет в нём ключ.
    try:
        yield
    except openai.APIStatusError as exc:
        raise ProviderError(f"{type(exc).__name__} ({exc.status_code})") from exc
    except openai.APIError as exc:
        raise ProviderError(type(exc).__name__) from exc
