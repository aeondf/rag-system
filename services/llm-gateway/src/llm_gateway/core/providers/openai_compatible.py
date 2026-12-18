import openai
from openai.types.chat import ChatCompletionMessageParam

from llm_gateway.core.providers.base import GenerationResult, ProviderError


class OpenAICompatibleProvider:
    def __init__(self, api_key: str, base_url: str, timeout_s: float) -> None:
        self._client = openai.AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=timeout_s)

    async def generate(self, model: str, system: str | None, prompt: str) -> GenerationResult:
        messages: list[ChatCompletionMessageParam] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        try:
            response = await self._client.chat.completions.create(model=model, messages=messages)
        # Текст ошибки провайдера наружу не отдаём: OpenAI, например, повторяет в нём ключ.
        except openai.APIStatusError as exc:
            raise ProviderError(f"{type(exc).__name__} ({exc.status_code})") from exc
        except openai.APIError as exc:
            raise ProviderError(type(exc).__name__) from exc

        usage = response.usage
        return GenerationResult(
            text=response.choices[0].message.content or "",
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
        )
