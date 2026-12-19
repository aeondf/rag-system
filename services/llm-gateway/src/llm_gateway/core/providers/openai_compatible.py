from collections.abc import Iterator
from contextlib import contextmanager

import openai
import pydantic
from openai.types.chat import ChatCompletionMessageParam

from llm_gateway.core.providers.base import (
    EmbeddingResult,
    GenerationResult,
    ProviderError,
    RerankHit,
)


class _RerankItem(pydantic.BaseModel):
    index: int
    relevance_score: float


class _RerankResponse(pydantic.BaseModel):
    results: list[_RerankItem]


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

    async def rerank(
        self, model: str, query: str, documents: list[str], top_n: int | None
    ) -> list[RerankHit]:
        body: dict[str, object] = {"model": model, "query": query, "documents": documents}
        if top_n is not None:
            body["top_n"] = top_n

        # Метода для rerank в SDK нет: шлём запрос сами, ответ проверяем своей схемой.
        with _provider_errors():
            raw = await self._client.post("/rerank", cast_to=object, body=body)
            response = _RerankResponse.model_validate(raw)

        items = sorted(response.results, key=lambda item: item.relevance_score, reverse=True)
        return [RerankHit(index=item.index, relevance_score=item.relevance_score) for item in items]


@contextmanager
def _provider_errors() -> Iterator[None]:
    # Текст ошибки провайдера наружу не отдаём: OpenAI, например, повторяет в нём ключ.
    try:
        yield
    except openai.APIStatusError as exc:
        raise ProviderError(f"{type(exc).__name__} ({exc.status_code})") from exc
    except openai.APIError as exc:
        raise ProviderError(type(exc).__name__) from exc
    except pydantic.ValidationError as exc:
        raise ProviderError("Unexpected response format") from exc
